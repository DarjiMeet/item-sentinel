"""FastAPI entry point: `uvicorn app.main:create_app --factory` from the backend/ directory."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api import events, products, sessions
from app.config import ROOT, Settings, load_settings
from app.db import Database
from app.session import Broadcaster, Catalog, ModelHub, SessionManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(settings: Settings | None = None, hub: ModelHub | None = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.broadcaster.loop = asyncio.get_running_loop()
        yield
        app.state.sessions.shutdown()

    app = FastAPI(title="Conference-room object monitoring demo", lifespan=lifespan)
    db = Database(settings.data_path / "app.db")
    hub = hub or ModelHub(settings)
    catalog = Catalog(settings, db, hub)
    bus = Broadcaster()
    app.state.settings = settings
    app.state.db = db
    app.state.hub = hub
    app.state.catalog = catalog
    app.state.broadcaster = bus
    app.state.sessions = SessionManager(settings, db, hub, catalog, bus)

    for r in (products.router, sessions.router, events.router):
        app.include_router(r, prefix="/api")

    @app.get("/api/health")
    def health():
        w = app.state.sessions.active
        return {"ok": True, "active_session": w.id if w else None}

    dist = ROOT / "frontend" / "dist"
    if dist.exists():  # serve the built dashboard when available
        app.mount("/", StaticFiles(directory=dist, html=True), name="ui")
    return app
