"""API smoke test: enroll -> session on a recorded video -> warm-up -> arm -> removal
event with clip -> review -> stop. Uses fake models and a real-time paced synthetic video."""
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.main import create_app
from app.session import ModelHub
from tests.fakes import ColorBlobDetector, HueEmbedder, Obj, make_video, reference_image, render


def scenario(t):
    objs = [Obj("blue", (400, 80, 450, 160))]
    x = 100 if t < 4.0 else int(100 + 200 * (t - 4.0))
    if x < 635:
        objs.append(Obj("red", (x, 260, x + 50, 340)))
    return objs, []


def wait_for(fn, timeout, step=0.1):
    end = time.time() + timeout
    while time.time() < end:
        v = fn()
        if v:
            return v
        time.sleep(step)
    raise AssertionError("timed out")


def jpg(img):
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_end_to_end_session(fast_settings, tmp_path):
    hub = ModelHub(fast_settings, detector_factory=ColorBlobDetector, embedder_factory=HueEmbedder)
    video = make_video(tmp_path / "room.avi", scenario, duration=9.0)
    with TestClient(create_app(fast_settings, hub)) as c:
        ids = {}
        for color in ("red", "blue"):
            files = [("files", (f"{color}{k}.jpg", jpg(reference_image(color, 200 + 40 * k)), "image/jpeg"))
                     for k in range(2)]
            r = c.post("/api/products", data={"name": f"{color} bottle", "category": "bottle"}, files=files)
            assert r.status_code == 200, r.text
            ids[color] = r.json()["id"]
        prods = c.get("/api/products").json()
        assert all(i["status"] == "ok" for p in prods for i in p["images"])

        r = c.post("/api/sessions", json={"source": str(video), "realtime": True})
        assert r.status_code == 200, r.text
        sid = r.json()["id"]
        assert c.post("/api/sessions", json={"source": str(video)}).status_code == 409  # one at a time

        with c.websocket_connect(f"/api/sessions/{sid}/updates") as ws:
            assert ws.receive_json()["type"] == "phase"

        # Arms by itself once warm-up ends; re-arming by hand still works.
        wait_for(lambda: c.get(f"/api/sessions/{sid}").json()["status"] == "armed", 5)
        assert c.post(f"/api/sessions/{sid}/arm").status_code == 200

        inst = c.get(f"/api/sessions/{sid}/instances").json()
        assert {i["product_id"] for i in inst if i["instance_id"]} == {ids["red"], ids["blue"]}

        wait_for(lambda: c.get(f"/api/sessions/{sid}").json()["status"] == "ended", 20)
        events = wait_for(lambda: [e for e in c.get(f"/api/sessions/{sid}/events").json()
                                   if e["clip_status"] != "processing"], 20)
        assert [(e["product_id"], e["type"]) for e in events] == [(ids["red"], "POSSIBLE_REMOVAL")]
        ev = events[0]
        assert ev["clip_status"] == "ready"
        # The clip is anchored on when it happened, not when the alert was decided.
        assert ev["t_incident"] is not None and ev["t_incident"] <= ev["t_stream"]
        assert ev["clip_moment_s"] is not None and ev["clip_moment_s"] > 0
        clip = c.get(f"/api/events/{ev['id']}/clip")
        assert clip.status_code == 200 and clip.headers["content-type"] == "video/mp4" and len(clip.content) > 1000
        assert c.get(f"/api/events/{ev['id']}/thumbnail").status_code == 200

        r = c.patch(f"/api/events/{ev['id']}", json={"review": "false_alert", "note": "staged test"})
        assert r.json()["review"] == "false_alert"
        assert c.post(f"/api/sessions/{sid}/stop").status_code == 200


def test_browser_camera_session(fast_settings):
    """Frames streamed over the ingest WebSocket drive a "browser" session like a camera."""
    hub = ModelHub(fast_settings, detector_factory=ColorBlobDetector, embedder_factory=HueEmbedder)
    frame = jpg(render((640, 400), [Obj("blue", (400, 80, 450, 160))], [], np.random.default_rng(0)))
    with TestClient(create_app(fast_settings, hub)) as c:
        sid = c.post("/api/sessions", json={"source": "browser"}).json()["id"]
        with c.websocket_connect(f"/api/sessions/{sid}/ingest") as ws:
            with c.websocket_connect(f"/api/sessions/{sid}/ingest") as other, pytest.raises(WebSocketDisconnect) as e:
                other.receive_bytes()
            assert e.value.code == 4409  # only one window streams a session
            end = time.time() + 6
            sent, replies = 0, []
            while c.get(f"/api/sessions/{sid}").json()["status"] != "armed":  # arms after warm-up
                assert time.time() < end, "never left warm-up"
                ws.send_bytes(frame)
                sent += 1
                replies.append(ws.receive_json())  # every frame is acknowledged
                time.sleep(0.03)
            health = c.get(f"/api/sessions/{sid}").json()["health"]
            assert health["camera_available"] and health["capture_fps"] > 5

            acks = [r["ack"] for r in replies if "ack" in r]
            assert acks == sorted(acks) and 0 < acks[-1] <= sent
            # The browser draws the detections over its own video: frame-pixel boxes, CSS colors.
            overlay = next(r["overlay"] for r in replies if r.get("overlay", {}).get("items"))
            assert (overlay["width"], overlay["height"]) == (640, 400) and len(overlay["region"]) >= 3
            box = next(i for i in overlay["items"] if i["kind"] == "box")
            assert 395 <= box["box"][0] <= 405 and box["color"].startswith("#")
            # Nobody watches the server-rendered preview, so none is drawn or encoded.
            assert c.app.state.sessions.worker_for(sid).previews == {True: None, False: None}
            # A viewer with names turned off gets that variant only; the other is still never drawn.
            w = c.app.state.sessions.worker_for(sid)
            w.preview_viewers[False] += 1
            for _ in range(40):
                ws.send_bytes(frame)
                ws.receive_json()
                if w.previews[False] is not None:
                    break
                time.sleep(0.03)
            assert w.previews[False] is not None and w.previews[True] is None
            w.preview_viewers[False] -= 1

            assert c.post(f"/api/sessions/{sid}/stop").status_code == 200
            ws.send_bytes(frame)
            with pytest.raises(WebSocketDisconnect) as e:
                while True:
                    ws.receive_json()
            assert e.value.code == 1000  # the session ended

        with c.websocket_connect("/api/sessions/nope/ingest") as ws, pytest.raises(WebSocketDisconnect) as e:
            ws.receive_bytes()
        assert e.value.code == 4404


def test_zoomed_browser_session_works_on_the_marked_region_only(fast_settings):
    """Full views streamed in are cropped to the zoom; everything comes back in zoomed pixels."""
    hub = ModelHub(fast_settings, detector_factory=ColorBlobDetector, embedder_factory=HueEmbedder)
    view = render((640, 400), [Obj("blue", (400, 80, 450, 160)), Obj("red", (40, 300, 90, 380))], [],
                  np.random.default_rng(0))
    region = [[320, 60], [500, 60], [500, 220], [320, 220]]
    with TestClient(create_app(fast_settings, hub)) as c:
        r = c.post("/api/sessions", json={"source": "browser", "polygon": region,
                                          "zoom": {"box": [300, 40, 520, 240], "frame": [640, 400]}})
        assert r.status_code == 200 and r.json()["zoom"] == {"box": [300, 40, 520, 240], "frame": [640, 400]}
        sid = r.json()["id"]
        with c.websocket_connect(f"/api/sessions/{sid}/ingest") as ws:
            overlay = None
            for _ in range(60):
                ws.send_bytes(jpg(view))
                reply = ws.receive_json()
                if reply.get("overlay", {}).get("items"):
                    overlay = reply["overlay"]
                    break
                time.sleep(0.03)
            assert overlay is not None
            assert (overlay["width"], overlay["height"]) == (220, 200)
            assert overlay["region"][0] == [20.0, 20.0]  # the region, moved into the zoomed view
            boxes = [i["box"] for i in overlay["items"] if i["kind"] == "box"]
            assert any(abs(b[0] - 100) <= 3 and abs(b[1] - 40) <= 3 for b in boxes)  # blue block, zoomed coords
            assert not any(b[1] > 200 for b in boxes)  # the red block outside the zoom is never seen
            c.post(f"/api/sessions/{sid}/stop")
        assert c.post("/api/sessions", json={"source": "browser",
                                             "zoom": {"box": [0, 0, 10, 10], "frame": [640, 400]}}).status_code == 400


def test_teaching_can_add_a_new_product_to_the_catalog(fast_settings):
    hub = ModelHub(fast_settings, detector_factory=ColorBlobDetector, embedder_factory=HueEmbedder)
    frame = jpg(render((640, 400), [Obj("red", (300, 150, 350, 230))], [], np.random.default_rng(0)))
    with TestClient(create_app(fast_settings, hub)) as c:
        assert c.get("/api/products").json() == []  # an empty catalog
        sid = c.post("/api/sessions", json={"source": "browser"}).json()["id"]

        def tracks():
            return c.get(f"/api/sessions/{sid}").json().get("live", {}).get("tracks", [])

        with c.websocket_connect(f"/api/sessions/{sid}/ingest") as ws:
            def stream_until(cond, timeout):
                end = time.time() + timeout
                while time.time() < end:
                    ws.send_bytes(frame)
                    time.sleep(0.03)
                    if v := cond():
                        return v
                raise AssertionError("timed out")

            t = stream_until(lambda: next((t for t in tracks() if t["last_match"]), None), 5)
            teach = f"/api/sessions/{sid}/teach"
            for bad in ({"name": "", "category": "stapler"}, {"name": "X", "category": "person"}):
                assert c.post(teach, json={"tracker_id": t["tracker_id"], "new_product": bad}).status_code == 400
            gone = c.post(teach, json={"tracker_id": 9999, "new_product": {"name": "Ghost", "category": "mug"}})
            assert gone.status_code == 409 and c.get("/api/products").json() == []  # nothing half-made

            r = c.post(teach, json={"tracker_id": t["tracker_id"],
                                    "new_product": {"name": "Red stapler", "category": "  Red   Stapler "}})
            assert r.status_code == 200
            p = r.json()
            assert (p["name"], p["category"]) == ("Red stapler", "red stapler")
            assert [i["status"] for i in p["images"]] == ["camera"] and p["labels"] == ["bottle"]
            assert [x["id"] for x in c.get("/api/products").json()] == [p["id"]]
            stream_until(lambda: any(x["product_id"] == p["id"] for x in tracks()), 6)  # recognized right away
            c.post(f"/api/sessions/{sid}/stop")


class VocabularyDetector(ColorBlobDetector):
    """Records the vocabulary an open-vocabulary detector would be asked to look for."""

    def __init__(self):
        self.vocabulary: list[str] = []

    def set_vocabulary(self, prompts):
        self.vocabulary = list(prompts)


def test_product_descriptions_drive_the_detector_vocabulary(fast_settings):
    det = VocabularyDetector()
    hub = ModelHub(fast_settings, detector_factory=lambda: det, embedder_factory=HueEmbedder)
    photo = [("files", ("a.jpg", jpg(reference_image("red", 240)), "image/jpeg"))]
    with TestClient(create_app(fast_settings, hub)) as c:
        hub.detector  # loaded: changes now apply immediately
        r = c.post("/api/products", data={"name": "Desk stapler", "category": "  Red   Stapler "}, files=photo)
        assert r.status_code == 200 and r.json()["category"] == "red stapler"
        assert det.vocabulary == ["red stapler"]
        for bad in ("", "person", "x" * 61):
            assert c.post("/api/products", data={"name": "X", "category": bad}, files=photo).status_code == 400
        c.delete(f"/api/products/{r.json()['id']}")
        assert det.vocabulary == []


def test_teaching_from_the_live_view_makes_an_unknown_object_recognized(fast_settings):
    hub = ModelHub(fast_settings, detector_factory=ColorBlobDetector, embedder_factory=HueEmbedder)
    frame = jpg(render((640, 400), [Obj("red", (300, 150, 350, 230))], [], np.random.default_rng(0)))
    blue_photo = [("files", ("b.jpg", jpg(reference_image("blue", 240)), "image/jpeg"))]
    with TestClient(create_app(fast_settings, hub)) as c:
        pid = c.post("/api/products", data={"name": "Marker", "category": "marker"}, files=blue_photo).json()["id"]
        bottle = c.post("/api/products", data={"name": "Flask", "category": "bottle"}, files=blue_photo).json()["id"]
        wait_for(lambda: c.get(f"/api/products/{bottle}").json()["images"][0]["status"] == "ok", 5)
        sid = c.post("/api/sessions", json={"source": "browser"}).json()["id"]

        def tracks():
            return c.get(f"/api/sessions/{sid}").json().get("live", {}).get("tracks", [])

        with c.websocket_connect(f"/api/sessions/{sid}/ingest") as ws:
            def stream_until(cond, timeout):
                end = time.time() + timeout
                while time.time() < end:
                    ws.send_bytes(frame)
                    time.sleep(0.03)
                    if v := cond():
                        return v
                raise AssertionError("timed out")

            # Seen, in the area, but only a blue reference exists: not recognized.
            t = stream_until(lambda: next((t for t in tracks() if t["last_match"]), None), 5)
            assert t["product_id"] is None and t["in_area"]
            crop = c.get(f"/api/sessions/{sid}/tracks/{t['tracker_id']}/crop")
            assert crop.status_code == 200 and crop.headers["content-type"] == "image/jpeg"

            # A "marker" the detector calls "bottle": teaching it records that label for the product.
            r = c.post(f"/api/sessions/{sid}/teach", json={"tracker_id": t["tracker_id"], "product_id": pid})
            # (Its photo can't be auto-cropped: this detector never says "marker".)
            assert r.status_code == 200 and [i["status"] for i in r.json()["images"]] == ["needs_crop", "camera"]
            assert c.get(f"/api/products/{pid}").json()["labels"] == ["bottle"]
            stream_until(lambda: any(x["product_id"] == pid for x in tracks()), 6)

            assert c.post(f"/api/sessions/{sid}/teach", json={"tracker_id": 9999, "product_id": pid}).status_code == 409
            assert c.post(f"/api/sessions/{sid}/teach", json={"tracker_id": 1, "product_id": "nope"}).status_code == 404
            c.post(f"/api/sessions/{sid}/stop")
