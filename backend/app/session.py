"""Model hub, catalog enrollment, and the single active monitoring session."""
from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import uuid
from pathlib import Path
from typing import Callable

import cv2

from app.api.events import with_product_names
from app.config import Settings
from app.db import Database
from app.events.engine import Output
from app.models import instance_label
from app.matching.matcher import ReferenceBank, build_groups, categories_compatible
from app.vision.capture import Zoom
from app.vision.detector import Detector
from app.vision.embedder import Embedder
from app.vision.enroll import embed_references, extract_reference, save_crop
from app.worker import SessionWorker, WorkerHooks

log = logging.getLogger(__name__)
LIVE_PHASES = {"starting", "warming_up", "ready", "armed", "needs_rebaseline"}


class ModelHub:
    """Loads the detector/encoder once (lazily) and serializes access to them."""

    def __init__(self, settings: Settings, detector_factory: Callable[[], Detector] | None = None,
                 embedder_factory: Callable[[], Embedder] | None = None):
        self.s = settings
        self._detector_factory = detector_factory or self._default_detector
        self._embedder_factory = embedder_factory or self._default_embedder
        self._detector: Detector | None = None
        self._embedder: Embedder | None = None
        self.lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._device: str | None = None
        self._prompts: list[str] = []
        self.groups = build_groups(settings.detector.category_groups)

    @property
    def device(self) -> str:
        if self._device is None:
            from app.vision.device import resolve_device

            self._device = resolve_device(self.s.device)
            log.info("inference device: %s", self._device)
        return self._device

    def _default_detector(self) -> Detector:
        from app.vision.detector import YoloDetector, YoloeDetector, is_open_vocabulary

        d = self.s.detector
        weights = self.s.path(d.weights)
        if not weights.exists():
            raise RuntimeError(f"detector weights missing at {weights}; run scripts/download_models.py")
        if not is_open_vocabulary(weights):
            return YoloDetector(str(weights), d.base_vocabulary, d.imgsz, d.conf, self.device)
        encoder = self.s.path(d.text_encoder)
        if not encoder.exists():
            raise RuntimeError(f"text encoder missing at {encoder}; run scripts/download_models.py")
        return YoloeDetector(str(weights), str(encoder), d.base_vocabulary, d.imgsz, d.conf, self.device)

    def _default_embedder(self) -> Embedder:
        from app.vision.embedder import Dinov2Embedder

        e = self.s.embedder
        model_dir = self.s.path(e.model_dir)
        if not model_dir.exists():
            raise RuntimeError(f"encoder weights missing at {model_dir}; run scripts/download_models.py")
        return Dinov2Embedder(model_dir, e.input_size, e.batch_size, e.torch_threads, self.device)

    @property
    def detector(self) -> Detector:
        with self._load_lock:
            if self._detector is None:
                det = self._detector_factory()
                if hasattr(det, "set_vocabulary"):
                    det.set_vocabulary(self._prompts)
                self._detector = det
            return self._detector

    def set_product_prompts(self, prompts: list[str]) -> None:
        """Make an open-vocabulary detector look for these product descriptions too.
        Applied now if the detector is loaded, else when it loads."""
        self._prompts = list(prompts)
        det = self._detector
        if det is not None and hasattr(det, "set_vocabulary"):
            with self.lock:
                det.set_vocabulary(self._prompts)

    @property
    def embedder(self) -> Embedder:
        with self._load_lock:
            if self._embedder is None:
                self._embedder = self._embedder_factory()
            return self._embedder

    def compatible_categories(self, category: str) -> set[str]:
        """Detector labels a reference photo of a product described as `category` may be cropped from."""
        return {c for c in self.detector.categories if categories_compatible(category, c, self.groups)}


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:32] or "product"
    return f"{s}-{uuid.uuid4().hex[:6]}"


class Catalog:
    def __init__(self, settings: Settings, db: Database, hub: ModelHub):
        self.s, self.db, self.hub = settings, db, hub
        self.root = settings.data_path / "products"
        self.sync_vocabulary()

    def sync_vocabulary(self) -> None:
        """Call after products are added, renamed or removed."""
        self.hub.set_product_prompts([p["category"] for p in self.db.products()])

    def create_product(self, name: str, category: str) -> str:
        """A new catalog entry (name and description already checked); returns its id. The
        detector starts looking for the description right away, also for photo auto-cropping."""
        pid = slugify(name)
        self.db.insert_product(pid, name, category)
        self.sync_vocabulary()
        return pid

    def image_dir(self, pid: str) -> Path:
        return self.root / pid / "images"

    def enroll_image(self, pid: str, img_id: str) -> None:
        p = self.db.product(pid)
        img_row = next((i for i in p["images"] if i["id"] == img_id), None) if p else None
        if img_row is None:
            return
        image = cv2.imread(img_row["original_path"])
        if image is None:
            self.db.upsert_image(img_id, pid, img_row["original_path"], None, None, "needs_crop",
                                 "could not decode image")
            return
        with self.hub.lock:
            compatible = self.hub.compatible_categories(p["category"]) | set(p.get("labels") or [])
            ex = extract_reference(image, self.hub.detector, compatible, self.hub.embedder)
        if ex.status != "ok":
            self.db.upsert_image(img_id, pid, img_row["original_path"], None, None, "needs_crop", ex.reason)
            return
        self._store_crop(pid, img_id, img_row["original_path"], image, list(ex.box), "ok")

    def manual_crop(self, pid: str, img_id: str, box: list[float]) -> bool:
        p = self.db.product(pid)
        img_row = next((i for i in p["images"] if i["id"] == img_id), None) if p else None
        image = cv2.imread(img_row["original_path"]) if img_row else None
        if image is None:
            return False
        h, w = image.shape[:2]
        x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
        if x2 - x1 < 8 or y2 - y1 < 8:
            return False
        self._store_crop(pid, img_id, img_row["original_path"], image, [x1, y1, x2, y2], "manual")
        return True

    def add_reference_from_frame(self, pid: str, frame, box) -> str:
        """Store a camera frame as a reference photo of this product, cropped to `box`.
        Same camera, distance and lighting as monitoring: the most useful reference there is."""
        img_id = uuid.uuid4().hex[:10]
        d = self.image_dir(pid)
        d.mkdir(parents=True, exist_ok=True)
        original = d / f"{img_id}.jpg"
        cv2.imwrite(str(original), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.db.upsert_image(img_id, pid, str(original), None, None, "processing")
        self._store_crop(pid, img_id, str(original), frame, list(box), "camera")
        return img_id

    def _store_crop(self, pid: str, img_id: str, original: str, image, box: list[float], status: str) -> None:
        crop_path = self.image_dir(pid) / f"{img_id}_crop.jpg"
        save_crop(image, tuple(box), crop_path)
        self.db.upsert_image(img_id, pid, original, str(crop_path), [round(v, 1) for v in box], status)
        with self.hub.lock:
            embed_references([crop_path], self.hub.embedder, self.root / pid / "emb")  # warm the cache
        self.db.execute("UPDATE products SET embedding_version=? WHERE id=?", (self.hub.embedder.version, pid))

    def add_label(self, pid: str, label: str) -> None:
        """Remember that the detector calls this product `label` (unless its description fits already)."""
        p = self.db.product(pid)
        if not p:
            return
        labels = list(p.get("labels") or [])
        if label in labels or categories_compatible(p["category"], label, self.hub.groups):
            return
        self.db.execute("UPDATE products SET labels_json=? WHERE id=?", (json.dumps(labels + [label]), pid))

    def build_bank(self) -> tuple[ReferenceBank, dict[str, str]]:
        refs, cats, names, labels = {}, {}, {}, {}
        for p in self.db.products():
            names[p["id"]] = p["name"]
            cats[p["id"]] = p["category"]
            labels[p["id"]] = p.get("labels") or []
            sets = []
            # Uploaded photos and in-camera views are scored as separate view sets.
            for statuses in (("ok", "manual"), ("camera",)):
                crops = [Path(i["crop_path"]) for i in p["images"]
                         if i["status"] in statuses and i["crop_path"] and Path(i["crop_path"]).exists()]
                if crops:
                    with self.hub.lock:
                        sets.append(embed_references(crops, self.hub.embedder, self.root / p["id"] / "emb"))
            if sets:
                refs[p["id"]] = sets
        return ReferenceBank(refs, cats, self.s.detector.category_groups, self.s.matching, labels), names


class Broadcaster:
    """Fan-out from worker threads to WebSocket subscribers on the asyncio loop."""

    def __init__(self):
        self.loop: asyncio.AbstractEventLoop | None = None
        self.subs: dict[str, set[asyncio.Queue]] = {}

    def subscribe(self, sid: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self.subs.setdefault(sid, set()).add(q)
        return q

    def unsubscribe(self, sid: str, q: asyncio.Queue) -> None:
        self.subs.get(sid, set()).discard(q)

    def publish(self, sid: str, msg: dict) -> None:
        if self.loop is None:
            return
        for q in list(self.subs.get(sid, ())):
            self.loop.call_soon_threadsafe(_put_drop_oldest, q, msg)


def _put_drop_oldest(q: asyncio.Queue, msg: dict) -> None:
    if q.full():
        q.get_nowait()
    q.put_nowait(msg)


class SessionManager:
    def __init__(self, settings: Settings, db: Database, hub: ModelHub, catalog: Catalog,
                 broadcaster: Broadcaster):
        self.s, self.db, self.hub, self.catalog, self.bus = settings, db, hub, catalog, broadcaster
        self.worker: SessionWorker | None = None
        self.names: dict[str, str] = {}
        n = db.mark_interrupted()
        if n:
            log.warning("%d session(s) were active at last shutdown; marked interrupted (re-arm required)", n)

    @property
    def active(self) -> SessionWorker | None:
        w = self.worker
        return w if w is not None and w.phase in LIVE_PHASES else None

    def create(self, source: str, polygon: list[list[float]] | None, realtime: bool = True,
               zoom: dict | None = None) -> str:
        """`zoom`: {"box", "frame"}, the part of the view to work on (ValueError if invalid)."""
        if self.active:
            raise RuntimeError("a session is already running; stop it first")
        z = Zoom.parse(zoom) if zoom else None
        bank, self.names = self.catalog.build_bank()
        sid = uuid.uuid4().hex[:10]
        thresholds = self.s.model_dump(include={"matching", "tracking", "events", "quality", "inference_max_fps"})
        self.db.insert_session(sid, source, polygon, thresholds, self.hub.embedder.version,
                               {"box": list(z.box), "frame": list(z.frame)} if z else None)
        hooks = WorkerHooks(self._on_outputs, self._on_clip, self._on_tick, self._on_phase)
        poly = [tuple(p) for p in polygon] if polygon else None
        clips = self.s.data_path / "clips" / sid
        w = SessionWorker(sid, source, self.s, self.hub.detector, self.hub.embedder, bank, self.names, poly,
                          clips, hooks, realtime=realtime, model_lock=self.hub.lock, zoom=z)
        self.worker = w
        try:
            w.start()
        except RuntimeError:
            self.db.set_session_status(sid, "failed", w.health.as_dict())
            raise
        return sid

    def worker_for(self, sid: str) -> SessionWorker | None:
        return self.worker if self.worker is not None and self.worker.id == sid else None

    def arm(self, sid: str) -> None:
        w = self.worker_for(sid)
        if w is None or w.phase not in ("ready", "armed", "needs_rebaseline"):
            raise RuntimeError("session is not ready to arm (wait for warm-up to finish)")
        w.arm()

    def latest_track(self, sid: str, tracker_id: int):
        """(frame, box, detector label) of a track in the newest processed frame. KeyError if not in view."""
        w = self.worker_for(sid)
        latest = w.latest if w is not None else None
        if latest is None or tracker_id not in latest[1]:
            raise KeyError(tracker_id)
        box, label = latest[1][tracker_id]
        return latest[0], box, label

    def teach(self, sid: str, tracker_id: int, product_id: str | None = None,
              new_product: tuple[str, str] | None = None) -> str:
        """Add what the camera sees in this track as a reference of the product, and the label
        the detector gives it as one the product may be detected under; the running session
        uses both straight away. With `new_product` (name, description), the product is
        created first, with this view as its first reference. Returns the product id.
        KeyError if the track is no longer in view (then nothing is created)."""
        frame, box, label = self.latest_track(sid, tracker_id)
        if new_product is not None:
            product_id = self.catalog.create_product(*new_product)
        self.catalog.add_reference_from_frame(product_id, frame, box)
        self.catalog.add_label(product_id, label)
        bank, names = self.catalog.build_bank()
        self.worker_for(sid).set_bank(bank, names)
        return product_id

    def stop(self, sid: str) -> None:
        w = self.worker_for(sid)
        if w is None:
            raise KeyError(sid)
        w.stop(wait=True)
        self.db.set_session_status(sid, w.phase, w.health.as_dict())

    def shutdown(self) -> None:
        if self.worker is not None:
            self.worker.stop(wait=True)
            self.db.set_session_status(self.worker.id, self.worker.phase, self.worker.health.as_dict())

    def instances(self, sid: str) -> list[dict]:
        w = self.worker_for(sid)
        if w is not None and w.snapshot:
            rows = list(w.snapshot.get("instances", []))
        else:
            rows = self.db.query("SELECT id AS instance_id, product_id, lifecycle, visibility, updated_t,"
                                 " tracker_history_json FROM instances WHERE session_id=?", (sid,))
        seen = {r["product_id"] for r in rows}
        products = self.db.products()
        names = {p["id"]: p["name"] for p in products}
        copies: dict[str, int] = {}
        for r in rows:
            copies[r["product_id"]] = copies.get(r["product_id"], 0) + 1
        for r in rows:
            r["product_name"] = instance_label(names.get(r["product_id"], r["product_id"]), r["instance_id"],
                                               copies[r["product_id"]])
        # Catalog products never discovered in this session are Not Seen; never assumed present.
        for p in products:
            if p["id"] not in seen:
                rows.append({"instance_id": None, "product_id": p["id"], "product_name": p["name"],
                             "lifecycle": "NOT_SEEN", "visibility": None, "monitored": False})
        return rows

    # ---- worker hooks (called from worker threads) --------------------------------
    def _on_outputs(self, sid: str, outputs: list[Output], t: float) -> None:
        w = self.worker_for(sid)
        for o in outputs:
            d = o.data
            if o.kind == "state":
                self.db.upsert_instance(sid, d["instance_id"], d["product_id"], d["lifecycle"], d["visibility"], t)
                if w and w.pipeline and d["instance_id"] in w.pipeline.registry.instances:
                    self.db.set_tracker_history(sid, d["instance_id"],
                                                w.pipeline.registry.instances[d["instance_id"]].tracker_history)
                self.bus.publish(sid, {"type": "state", **d})
            elif o.kind == "event_opened":
                if self.db.insert_event(d):
                    self.bus.publish(sid, {"type": "event", "event": self._named(self.db.event(d["id"]))})
            elif o.kind == "event_updated":
                patch = {k: v for k, v in d.items() if k in ("type", "status", "reasons")}
                ev = self.db.update_event(d["id"], d.get("timeline_entry"), **patch)
                if ev:
                    self.bus.publish(sid, {"type": "event", "event": self._named(ev)})

    def _on_clip(self, event_id: str, status: str, clip: Path | None, thumb: Path | None,
                 moment_s: float | None = None) -> None:
        ev = self.db.update_event(event_id, None, clip_status=status, clip_path=str(clip) if clip else None,
                                  thumb_path=str(thumb) if thumb else None, clip_moment_s=moment_s)
        if ev:
            self.bus.publish(ev["session_id"], {"type": "event", "event": self._named(ev)})

    def _named(self, ev: dict) -> dict:
        return with_product_names(self.db, [ev])[0]

    def _on_tick(self, sid: str, snapshot: dict) -> None:
        self.bus.publish(sid, {"type": "tick", **snapshot})

    def _on_phase(self, sid: str, phase: str) -> None:
        w = self.worker_for(sid)
        self.db.set_session_status(sid, phase, w.health.as_dict() if w else None)
        self.bus.publish(sid, {"type": "phase", "phase": phase})
