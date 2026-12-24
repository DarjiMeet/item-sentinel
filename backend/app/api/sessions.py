from __future__ import annotations

import asyncio
import shutil
import uuid
from pathlib import Path

import cv2
from fastapi import APIRouter, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from app.api.events import with_product_names
from app.api.products import checked_product
from app.vision.capture import PushSource, grab_snapshot
from app.vision.quality import crop

router = APIRouter()
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _videos_dir(request: Request) -> Path:
    d = request.app.state.settings.data_path / "videos"
    d.mkdir(parents=True, exist_ok=True)
    return d


@router.get("/videos")
def list_videos(request: Request):
    d = _videos_dir(request)
    return [{"name": p.name, "path": str(p), "bytes": p.stat().st_size}
            for p in sorted(d.iterdir()) if p.suffix.lower() in VIDEO_EXT]


@router.post("/videos")
def upload_video(request: Request, file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(400, "unsupported video type")
    path = _videos_dir(request) / f"{Path(file.filename).stem[:40]}-{uuid.uuid4().hex[:6]}{ext}"
    with open(path, "wb") as out:
        shutil.copyfileobj(file.file, out)
    return {"name": path.name, "path": str(path)}


@router.get("/sources/snapshot")
async def snapshot(source: str):
    frame = await run_in_threadpool(grab_snapshot, source)
    if frame is None:
        raise HTTPException(404, f"could not read a frame from {source!r}")
    ok, buf = cv2.imencode(".jpg", frame)
    return Response(buf.tobytes(), media_type="image/jpeg",
                    headers={"X-Frame-Width": str(frame.shape[1]), "X-Frame-Height": str(frame.shape[0])})


class ZoomBody(BaseModel):
    box: list[float]  # x1, y1, x2, y2 in pixels of the full view
    frame: list[int]  # width, height of the full view


class SessionBody(BaseModel):
    source: str
    polygon: list[list[float]] | None = None
    realtime: bool = True
    # Work on this part of the view only (the marked region plus a margin). A browser source
    # crops before streaming; other sources are cropped here.
    zoom: ZoomBody | None = None


@router.post("/sessions")
async def create_session(request: Request, body: SessionBody):
    mgr = request.app.state.sessions
    try:
        sid = await run_in_threadpool(mgr.create, body.source, body.polygon, body.realtime,
                                      body.zoom.model_dump() if body.zoom else None)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return request.app.state.db.one("SELECT * FROM sessions WHERE id=?", (sid,))


@router.get("/sessions")
def list_sessions(request: Request):
    return request.app.state.db.query("SELECT * FROM sessions ORDER BY created_at DESC LIMIT 50")


@router.get("/sessions/active")
def active_session(request: Request):
    w = request.app.state.sessions.active
    return {"session_id": w.id if w else None, "phase": w.phase if w else None}


@router.get("/sessions/{sid}")
def get_session(request: Request, sid: str):
    s = request.app.state.db.one("SELECT * FROM sessions WHERE id=?", (sid,))
    if not s:
        raise HTTPException(404)
    w = request.app.state.sessions.worker_for(sid)
    if w:
        s["status"] = w.phase
        s["health"] = w.health.as_dict()
        s["live"] = w.snapshot
    return s


@router.post("/sessions/{sid}/arm")
def arm(request: Request, sid: str):
    try:
        request.app.state.sessions.arm(sid)
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"armed": True}


@router.post("/sessions/{sid}/stop")
async def stop(request: Request, sid: str):
    try:
        await run_in_threadpool(request.app.state.sessions.stop, sid)
    except KeyError:
        raise HTTPException(404, "session is not running")
    return {"stopped": sid}


class NewProductBody(BaseModel):
    name: str
    category: str  # what it is, e.g. "hand sanitizer"


class TeachBody(BaseModel):
    tracker_id: int
    # An existing catalog product, or a new one to add to the catalog with this view.
    product_id: str | None = None
    new_product: NewProductBody | None = None


@router.post("/sessions/{sid}/teach")
async def teach(request: Request, sid: str, body: TeachBody):
    """Use what the camera currently sees in a track as a reference photo of a product,
    optionally creating that product in the catalog."""
    st = request.app.state
    new = None
    if body.new_product is not None:
        new = checked_product(st.settings, body.new_product.name, body.new_product.category)
    elif not body.product_id or not st.db.product(body.product_id):
        raise HTTPException(404, "unknown product")
    try:
        pid = await run_in_threadpool(st.sessions.teach, sid, body.tracker_id, body.product_id, new)
    except KeyError:
        raise HTTPException(409, "that object is no longer in view; try again while it's visible")
    return st.db.product(pid)


@router.get("/sessions/{sid}/tracks/{tracker_id}/crop")
def track_crop(request: Request, sid: str, tracker_id: int):
    """What the camera sees of one tracked object right now (JPEG)."""
    try:
        frame, box, _ = request.app.state.sessions.latest_track(sid, tracker_id)
    except KeyError:
        raise HTTPException(404, "not in view")
    ok, buf = cv2.imencode(".jpg", crop(frame, box, pad=0.15), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/sessions/{sid}/instances")
def instances(request: Request, sid: str):
    return request.app.state.sessions.instances(sid)


@router.get("/sessions/{sid}/events")
def session_events(request: Request, sid: str):
    db = request.app.state.db
    return with_product_names(db, db.events(sid))


@router.get("/sessions/{sid}/preview")
async def preview(request: Request, sid: str, names: bool = True):
    """MJPEG of the session's view with the detections drawn on it; names=false leaves out the
    labels (product names and the like), keeping boxes and the region."""
    w = request.app.state.sessions.worker_for(sid)
    if w is None:
        raise HTTPException(404, "session is not running")
    cap = request.app.state.settings.preview_max_fps
    # Uncapped: poll often enough to forward each new frame as soon as it exists.
    interval = 1.0 / cap if cap > 0 else 0.005

    async def stream():
        last = None
        w.preview_viewers[names] += 1  # the worker only renders a preview while someone watches it
        try:
            while w.phase not in ("stopped", "ended", "failed") or last is None:
                if await request.is_disconnected():
                    return
                frame = w.previews[names]
                if frame is not None and frame is not last:
                    last = frame
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                await asyncio.sleep(interval)
                if w.phase in ("stopped", "ended", "failed") and last is None:
                    return
        finally:
            w.preview_viewers[names] -= 1

    return StreamingResponse(stream(), media_type="multipart/x-mixed-replace; boundary=frame")


@router.websocket("/sessions/{sid}/ingest")
async def ingest(ws: WebSocket, sid: str):
    """Camera frames from the browser for a "browser" session: one binary JPEG per message.

    Replies are JSON objects with either or both of:
      ack: the number of frames received so far. The browser keeps only a few frames
           unacknowledged, so over a slow link (e.g. a tunnel) it sends fewer frames
           instead of queueing them and falling behind.
      overlay: what to draw over the browser's own live video for the newest processed
           frame (see worker.overlay_message), so no video has to come back.
    Close codes: 4404 = no running browser session with this id, 4409 = another window
    is already streaming, 1000 = the session ended.
    """
    await ws.accept()
    w = ws.app.state.sessions.worker_for(sid)
    src = w.source if w is not None else None
    if not isinstance(src, PushSource):
        await ws.close(code=4404)
        return
    if src.client_connected:
        await ws.close(code=4409)
        return
    src.client_connected = True
    loop = asyncio.get_running_loop()
    # Newest state to send; whatever piles up during a send is coalesced into the next one.
    out: dict = {"ack": 0, "overlay": None}
    wake = asyncio.Event()

    def offer_overlay(overlay: dict) -> None:  # called on the inference thread
        def put():
            out["overlay"] = overlay
            wake.set()
        try:
            loop.call_soon_threadsafe(put)
        except RuntimeError:  # event loop closed: shutting down
            pass

    async def send_replies():
        acked = 0
        try:
            while True:
                await wake.wait()
                wake.clear()
                reply = {}
                if out["ack"] != acked:
                    reply["ack"] = acked = out["ack"]
                if out["overlay"] is not None:
                    reply["overlay"], out["overlay"] = out["overlay"], None
                if reply:
                    await ws.send_json(reply)
        except Exception:  # the socket closed; the receive loop ends the handler
            pass

    # One task does all the sending: concurrent sends on one socket are not safe.
    sender = asyncio.create_task(send_replies())
    w.overlay_sink = offer_overlay
    ended = False
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes"):
                if not src.push(msg["bytes"]):
                    ended = True
                    break
                out["ack"] += 1
                wake.set()
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        if w.overlay_sink is offer_overlay:
            w.overlay_sink = None
        sender.cancel()
        src.client_connected = False
    if ended:
        await ws.close(code=1000)


@router.websocket("/sessions/{sid}/updates")
async def updates(ws: WebSocket, sid: str):
    await ws.accept()
    bus = ws.app.state.broadcaster
    q = bus.subscribe(sid)
    # The client never sends; reading only detects a disconnect, which would otherwise
    # go unnoticed once the session stops publishing and leave this handler waiting forever.
    received = asyncio.ensure_future(ws.receive())
    try:
        w = ws.app.state.sessions.worker_for(sid)
        if w is not None:
            await ws.send_json({"type": "phase", "phase": w.phase})
        while True:
            msg = asyncio.ensure_future(q.get())
            await asyncio.wait({msg, received}, return_when=asyncio.FIRST_COMPLETED)
            if received.done():
                msg.cancel()
                if received.result()["type"] == "websocket.disconnect":
                    return
                received = asyncio.ensure_future(ws.receive())
                continue
            await ws.send_json(msg.result())
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        received.cancel()
        bus.unsubscribe(sid, q)
