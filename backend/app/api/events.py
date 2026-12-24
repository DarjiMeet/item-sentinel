from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.models import instance_label

router = APIRouter()


def with_product_names(db, events: list[dict]) -> list[dict]:
    """Adds each event's product name (events store only the product id), numbered when the
    session saw several copies of that product ("Water bottle #2")."""
    names = {p["id"]: p["name"] for p in db.query("SELECT id, name FROM products")}
    copies = {(r["session_id"], r["product_id"]): r["n"] for r in db.query(
        "SELECT session_id, product_id, COUNT(*) AS n FROM instances GROUP BY session_id, product_id")}
    for ev in events:
        name = names.get(ev["product_id"], ev["product_id"])
        ev["product_name"] = instance_label(name, ev["instance_id"], copies.get((ev["session_id"], ev["product_id"]), 1))
    return events


@router.get("/events")
def recent_events(request: Request):
    db = request.app.state.db
    return with_product_names(db, db.events())


@router.get("/events/{eid}")
def get_event(request: Request, eid: str):
    db = request.app.state.db
    ev = db.event(eid)
    if not ev:
        raise HTTPException(404)
    return with_product_names(db, [ev])[0]


class ReviewBody(BaseModel):
    review: Literal["reviewed", "false_alert"] | None
    note: str | None = None


@router.patch("/events/{eid}")
def review_event(request: Request, eid: str, body: ReviewBody):
    db = request.app.state.db
    if not db.event(eid):
        raise HTTPException(404)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return with_product_names(db, [db.update_event(eid, None, review=body.review, review_note=body.note,
                                       reviewed_at=now if body.review else None)])[0]


def _file(request: Request, eid: str, field: str, media: str):
    ev = request.app.state.db.event(eid)
    if not ev:
        raise HTTPException(404)
    path = ev.get(field)
    if not path or not Path(path).exists():
        raise HTTPException(404, f"clip status: {ev['clip_status']}")
    return FileResponse(path, media_type=media)


@router.get("/events/{eid}/clip")
def clip(request: Request, eid: str):
    return _file(request, eid, "clip_path", "video/mp4")


@router.get("/events/{eid}/thumbnail")
def thumbnail(request: Request, eid: str):
    return _file(request, eid, "thumb_path", "image/jpeg")
