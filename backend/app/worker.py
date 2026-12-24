"""Per-frame pipeline and the background session worker.

Pipeline.process() is synchronous and deterministic for a given frame sequence;
the replay script calls it directly. SessionWorker runs it in one background
thread fed by a capture thread through a single-slot latest-frame buffer, so the
UI never falls progressively behind real time.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from app.config import Settings
from app.events.engine import EventEngine, Output
from app.events.evidence import ClipCallback, EvidenceRecorder
from app.matching.matcher import ReferenceBank
from app.models import (Box, Detection, InstanceObs, Lifecycle, MatchResult, MatchStatus, PersonObs, TrackObs,
                        instance_label)
from app.tracking.bytetrack import ByteTrackAdapter
from app.tracking.registry import InstanceRegistry
from app.vision.capture import Health, PushSource, SceneMonitor, Zoom, open_source
from app.vision.detector import PERSON, Detector
from app.vision.embedder import Embedder
from app.vision.quality import assess, crop

log = logging.getLogger(__name__)


@dataclass
class FrameResult:
    t: float
    instances: list[InstanceObs]
    persons: list[PersonObs]
    tracks: list[TrackObs]
    outputs: list[Output]
    latency_ms: float = 0.0


class Pipeline:
    def __init__(self, session_id: str, settings: Settings, detector: Detector, embedder: Embedder,
                 bank: ReferenceBank, frame_size: tuple[int, int],
                 polygon: list[tuple[float, float]] | None = None, inference_fps: float | None = None):
        self.s = settings
        self.detector, self.embedder, self.bank = detector, embedder, bank
        fps = inference_fps or settings.inference_max_fps or 30.0
        self.product_tracker = ByteTrackAdapter(settings.tracking, fps)
        self.person_tracker = ByteTrackAdapter(settings.tracking, fps)
        self.registry = InstanceRegistry(settings.tracking, frame_size)
        self.engine = EventEngine(session_id, settings.events, frame_size, polygon)
        self.frame_size = frame_size
        self.focus = self._focus_box(polygon, frame_size) if settings.detector.focus_on_region else None
        # How each monitored item looks at its resting spot (appearance embedding), for spot
        # checks when the detector loses it.
        self.rest_look: dict[str, np.ndarray] = {}

    def _focus_box(self, polygon, frame_size) -> tuple[int, int, int, int] | None:
        """The part of the frame worth detecting in: the table region plus a margin."""
        if not polygon or len(polygon) < 3:
            return None
        w, h = frame_size
        xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
        m = self.s.detector.region_margin
        mx, my = (max(xs) - min(xs)) * m, (max(ys) - min(ys)) * m
        x1, y1 = int(max(0, min(xs) - mx)), int(max(0, min(ys) - my))
        x2, y2 = int(min(w, max(xs) + mx)), int(min(h, max(ys) + my))
        if (x2 - x1) * (y2 - y1) > 0.6 * w * h:
            return None  # the region is most of the frame: nothing to gain
        return x1, y1, x2, y2

    def _detect(self, frame: np.ndarray) -> list[Detection]:
        if self.focus is None:
            return self.detector.detect(frame)
        x1, y1, x2, y2 = self.focus
        return [Detection((d.box[0] + x1, d.box[1] + y1, d.box[2] + x1, d.box[3] + y1), d.conf, d.category,
                          None if d.outline is None else d.outline + (x1, y1))
                for d in self.detector.detect(frame[y1:y2, x1:x2])]

    def set_rate(self, inference_fps: float) -> None:
        self.product_tracker.set_rate(inference_fps)
        self.person_tracker.set_rate(inference_fps)

    def process(self, frame: np.ndarray, t: float, camera_ok: bool = True) -> FrameResult:
        t0 = time.perf_counter()
        dets = self._detect(frame)
        persons = [PersonObs(tid, d.box, d.outline) for tid, d in
                   self.person_tracker.update([d for d in dets if d.category == PERSON])]
        products = self.product_tracker.update([d for d in dets if d.category != PERSON
                                                and d.category in self.detector.categories])
        person_boxes = [p.box for p in persons]

        obs: list[TrackObs] = []
        to_embed: list[tuple[TrackObs, np.ndarray]] = []
        emb_by_tid: dict[int, np.ndarray] = {}
        for tid, d in products:
            q = assess(frame, d.box, persons, self.s.quality)
            o = TrackObs(tid, d.box, d.conf, d.category, q.ok, q.reasons)
            if self.registry.needs_recognition(tid, t):
                if q.ok:
                    to_embed.append((o, crop(frame, d.box)))
                else:
                    o.match = MatchResult(MatchStatus.LOW_QUALITY, None, 0.0)
            obs.append(o)
        if to_embed:
            if len(self.bank):
                embs = self.embedder.embed([c for _, c in to_embed])
                for (o, _), e in zip(to_embed, embs):
                    o.match = self.bank.match(e, o.category)
                    emb_by_tid[o.tracker_id] = e
            else:
                for o, _ in to_embed:
                    o.match = MatchResult(MatchStatus.UNKNOWN, None, 0.0)

        instances = self.registry.update(t, obs)
        attached = {i.tracker_id for i in instances if i.measured}
        other_boxes: list[Box] = [o.box for o in obs if o.tracker_id not in attached]
        spots = self._spot_checks(frame, t)
        outputs = self.engine.step(t, instances, persons, other_boxes, camera_ok, spots)
        for i in instances:
            if i.measured and i.tracker_id in emb_by_tid and self.engine.at_rest(i.instance_id, i.box):
                self.rest_look[i.instance_id] = emb_by_tid[i.tracker_id]
        return FrameResult(t, instances, persons, obs, outputs, (time.perf_counter() - t0) * 1000)

    def _spot_checks(self, frame: np.ndarray, t: float) -> dict[str, float]:
        """For items the detector has lost: how much their resting spot still looks like them."""
        due = [(iid, box) for iid, box in self.engine.spot_check_candidates(t) if iid in self.rest_look]
        if not due:
            return {}
        embs = self.embedder.embed([crop(frame, box) for _, box in due])
        sims = {}
        for (iid, _), e in zip(due, embs):
            ref = self.rest_look[iid]
            sims[iid] = float(ref @ e / max(float(np.linalg.norm(ref) * np.linalg.norm(e)), 1e-12))
        return sims

    # ---- preview -------------------------------------------------------------------
    def overlay(self, r: FrameResult, names: dict[str, str]) -> list[tuple]:
        """What the preview should draw for this result, as plain values. Cheap, and taken on
        the inference thread, so rendering elsewhere never reads tracker state mid-update.
        Ops are in label priority order: catalog items first, the rest only where they fit."""
        ops: list[tuple] = []
        inst_by_tid = {i.tracker_id: i for i in r.instances if i.measured}
        label = self.label_for(names)
        states = {it.instance_id: it for it in self.engine.items.values()}
        unknown = []
        for o in r.tracks:
            inst = inst_by_tid.get(o.tracker_id)
            if inst is None:
                if self.engine.in_area(o.box):  # objects outside the monitored area are not drawn
                    unknown.append(o)
                continue
            st = states.get(inst.instance_id)
            color = _LC_COLORS.get(st.lifecycle if st else Lifecycle.CANDIDATE, (0, 200, 0))
            path = [(x, y) for _, x, y in list(self.registry.instances[inst.instance_id].path)[-30:]]
            ops += [("path", path, color), ("box", o.box, color, 1, False),
                    ("label", o.box, label(inst.instance_id, inst.product_id), color, True)]
        diag = math.hypot(*self.frame_size)
        for i in r.instances:
            if i.measured or i.uncertainty_px > 0.35 * diag:  # too uncertain to draw a location at all
                continue
            ops += [("box", i.box, _LOST, 1, True),
                    ("label", i.box, f"last seen: {label(i.instance_id, i.product_id)}", _LOST, True)]
        for o in unknown:
            ops += [("box", o.box, _UNKNOWN, 0, False), ("label", o.box, f"? {o.category}", _UNKNOWN, False)]
        for p in r.persons:
            ops += [("box", p.box, _PERSON, 0, False), ("label", p.box, "person", _PERSON, False)]
        return ops

    def label_for(self, names: dict[str, str]) -> Callable[[str, str], str]:
        """(instance_id, product_id) -> display name, numbering copies of a product."""
        copies: dict[str, int] = {}
        for inst in self.registry.instances.values():
            copies[inst.product_id] = copies.get(inst.product_id, 0) + 1
        return lambda iid, pid: instance_label(names.get(pid, pid), iid, copies.get(pid, 1))

    def annotate(self, frame: np.ndarray, r: FrameResult, names: dict[str, str], header: str,
                 max_width: int = 0) -> np.ndarray:
        return render_preview(frame, self.engine.polygon, self.overlay(r, names), header, max_width)


def overlay_message(ops: list[tuple], polygon: np.ndarray, frame_size: tuple[int, int], t: float) -> dict:
    """The overlay as JSON, for a browser that draws it over its own live view of the camera.
    Coordinates are frame pixels; colors are CSS hex."""
    def css(bgr) -> str:
        return f"#{bgr[2]:02x}{bgr[1]:02x}{bgr[0]:02x}"

    def rnd(box) -> list[float]:
        return [round(float(v), 1) for v in box]

    items = []
    for op in ops:
        if op[0] == "path":
            items.append({"kind": "path", "points": [rnd(p) for p in op[1]], "color": css(op[2])})
        elif op[0] == "box":
            _, box, color, extra, dashed = op
            items.append({"kind": "box", "box": rnd(box), "color": css(color), "bold": bool(extra), "dashed": dashed})
        else:
            _, box, text, color, required = op
            items.append({"kind": "label", "box": rnd(box), "text": text, "color": css(color), "required": required})
    return {"t": round(t, 3), "width": frame_size[0], "height": frame_size[1],
            "region": [rnd(p) for p in np.asarray(polygon).reshape(-1, 2)], "items": items}


def render_preview(frame: np.ndarray, polygon: np.ndarray, ops: list[tuple], header: str,
                   max_width: int = 0) -> np.ndarray:
    """Preview frame with the overlay drawn on it, at most `max_width` wide (0 = full size)."""
    k = max_width / frame.shape[1] if 0 < max_width < frame.shape[1] else 1.0
    img = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else frame.copy()

    def sc(b: Box) -> Box:
        return (b[0] * k, b[1] * k, b[2] * k, b[3] * k)

    labels = _Labels(img)
    thick = labels.line
    cv2.polylines(img, [(polygon * k).astype(np.int32)], True, (200, 200, 0), thick, cv2.LINE_AA)
    for op in ops:
        if op[0] == "path":
            pts = [(int(x * k), int(y * k)) for x, y in op[1]]
            for a, b in zip(pts, pts[1:]):
                cv2.line(img, a, b, op[2], thick, cv2.LINE_AA)
        elif op[0] == "box":
            _, box, color, extra, dashed = op
            (_dashed_rect if dashed else _rect)(img, sc(box), color, thick + extra)
        else:
            _, box, text, color, required = op
            labels.add(sc(box), text, color, required)
    cv2.rectangle(img, (0, 0), (img.shape[1], labels.header_h), (0, 0, 0), -1)
    cv2.putText(img, header, (6, labels.header_h - 6), _FONT, labels.scale, (255, 255, 255), labels.text_th,
                cv2.LINE_AA)
    return img


_LC_COLORS = {
    Lifecycle.PRESENT: (0, 200, 0), Lifecycle.CANDIDATE: (0, 200, 200), Lifecycle.MOVING: (255, 160, 0),
    Lifecycle.PENDING_VERIFICATION: (0, 200, 255), Lifecycle.POSSIBLE_REMOVAL: (0, 0, 255),
    Lifecycle.RETURNED: (255, 0, 255), Lifecycle.UNRESOLVED: (128, 128, 255),
}
_UNKNOWN = (0, 165, 255)
_PERSON = (170, 170, 170)
_LOST = (0, 0, 255)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _rect(img, b: Box, color, th: int) -> None:
    cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color, th)


class _Labels:
    """Draws box labels on solid chips sized to the frame, placing each where it doesn't
    cover a label already drawn: above the box, else inside its top, else below it."""

    def __init__(self, img: np.ndarray):
        self.img = img
        h, w = img.shape[:2]
        self.scale = min(0.9, max(0.42, w / 2000))
        self.text_th = 1 if self.scale < 0.65 else 2
        self.line = 1 if w < 1000 else 2
        self.header_h = int(26 * self.scale / 0.5)
        self.placed: list[tuple[int, int, int, int]] = []

    def add(self, box: Box, text: str, color, required: bool = True) -> None:
        (tw, th), base = cv2.getTextSize(text, _FONT, self.scale, self.text_th)
        pad = max(2, int(4 * self.scale))
        cw, ch = tw + 2 * pad, th + base + 2 * pad
        H, W = self.img.shape[:2]
        x = min(max(0, int(box[0])), max(0, W - cw))
        spots = [int(box[1]) - ch, int(box[1]), int(box[3])]
        for y in spots:
            y = min(max(self.header_h, y), max(self.header_h, H - ch))
            r = (x, y, x + cw, y + ch)
            if not any(r[0] < p[2] and p[0] < r[2] and r[1] < p[3] and p[1] < r[3] for p in self.placed):
                break
        else:
            if not required:
                return  # crowded: keep the box, drop the label
        self.placed.append(r)
        cv2.rectangle(self.img, (r[0], r[1]), (r[2], r[3]), color, -1)
        ink = (0, 0, 0) if 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2] > 140 else (255, 255, 255)
        cv2.putText(self.img, text, (r[0] + pad, r[3] - pad - base), _FONT, self.scale, ink, self.text_th,
                    cv2.LINE_AA)


def _dashed_rect(img, b: Box, color, th: int = 2, dash: int = 8) -> None:
    x1, y1, x2, y2 = map(int, b)
    for (ax, ay, bx, by) in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        n = max(1, int(math.hypot(bx - ax, by - ay) // dash))
        for k in range(0, n, 2):
            p = (int(ax + (bx - ax) * k / n), int(ay + (by - ay) * k / n))
            q = (int(ax + (bx - ax) * min(k + 1, n) / n), int(ay + (by - ay) * min(k + 1, n) / n))
            cv2.line(img, p, q, color, th)


# ---------------------------------------------------------------------------------
@dataclass
class WorkerHooks:
    on_outputs: Callable[[str, list[Output], float], None]
    on_clip: ClipCallback
    on_tick: Callable[[str, dict], None]
    on_phase: Callable[[str, str], None]


@dataclass
class _Slot:
    frame: np.ndarray | None = None
    t: float = 0.0
    seq: int = 0
    cond: threading.Condition = field(default_factory=threading.Condition)


class SessionWorker:
    """phase: starting -> warming_up -> ready -> armed -> (needs_rebaseline) -> ended/stopped/failed"""

    def __init__(self, session_id: str, source: str, settings: Settings, detector: Detector,
                 embedder: Embedder, bank: ReferenceBank, product_names: dict[str, str],
                 polygon: list[tuple[float, float]] | None, clips_dir: Path, hooks: WorkerHooks,
                 realtime: bool = True, model_lock: threading.Lock | None = None, zoom: Zoom | None = None):
        self.id = session_id
        self.s = settings
        self.source = open_source(source)
        self.detector, self.embedder, self.bank = detector, embedder, bank
        self.names = product_names
        # With a zoom, every frame is the zoomed part of the view, and the region is moved into it.
        self.zoom = zoom
        self.polygon = zoom.to_zoomed(polygon) if zoom and polygon else polygon
        self.hooks = hooks
        self.realtime = realtime
        self.model_lock = model_lock or threading.Lock()
        self.health = Health(device=getattr(detector, "device", ""))
        self.scene = SceneMonitor(settings.health, detect_frozen=not self.source.is_file)
        self.evidence = EvidenceRecorder(settings.evidence, clips_dir, hooks.on_clip)
        # JPEG sources (the browser camera) hand every frame to evidence as it arrives.
        if isinstance(self.source, PushSource):
            self.source.on_frame = self.evidence.push_jpeg
        self.slot = _Slot()
        self.stop_flag = threading.Event()
        self.commands: list[str] = []
        self.phase = "starting"
        self.pipeline: Pipeline | None = None
        self.start_t: float | None = None
        self.last_t = 0.0
        # Newest server-rendered preview (JPEG), with names on the boxes (True) or without (False).
        self.previews: dict[bool, bytes | None] = {True: None, False: None}
        self.preview_cond = threading.Condition()
        # Open preview streams per variant. A variant nobody watches is never drawn or encoded.
        self.preview_viewers: dict[bool, int] = {True: 0, False: 0}
        # Receives each processed frame's overlay as JSON (overlay_message), for the browser
        # streaming the camera: it shows its own live video and draws this over it.
        self.overlay_sink: Callable[[dict], None] | None = None
        # Newest (frame, overlay, header, variants) for the preview thread; replaced, never queued.
        self._preview_job: tuple | None = None
        self._preview_job_cond = threading.Condition()
        self.snapshot: dict = {}
        # Newest processed frame with the box and detector label of every track in it, for teaching.
        self.latest: tuple[np.ndarray, dict[int, tuple[Box, str]]] | None = None
        # Where people and objects were last seen: the camera-movement check ignores them.
        self._moving: list[Box] = []
        self._shifted_at = 0.0
        self.last_frame_wall = 0.0
        self._threads: list[threading.Thread] = []

    # ---- control -----------------------------------------------------------------
    def start(self) -> None:
        if not self.source.open():
            self._set_phase("failed")
            self.health.notes.append(f"could not open source {self.source.raw!r}")
            raise RuntimeError(f"could not open video source {self.source.raw!r}")
        self.health.camera_available = True
        for target, name in ((self._capture_loop, "capture"), (self._inference_loop, "inference"),
                             (self._preview_loop, "preview")):
            th = threading.Thread(target=target, name=f"{name}-{self.id}", daemon=True)
            th.start()
            self._threads.append(th)

    def arm(self) -> None:
        self.commands.append("arm")

    def _preview_loop(self) -> None:
        """Renders and JPEG-encodes the newest preview off the inference thread. When it falls
        behind, older frames are skipped."""
        # JPEG work stays on the CPU: measured end to end, nvJPEG on the GPU cost ~4.5 fps of
        # detection (it competes with the detector for the GPU) while saving little CPU.
        while not self.stop_flag.is_set():
            with self._preview_job_cond:
                self._preview_job_cond.wait_for(lambda: self._preview_job is not None or self.stop_flag.is_set(), 0.5)
                job, self._preview_job = self._preview_job, None
            if job is None or self.pipeline is None:
                continue
            frame, ops, header, variants = job
            for names in variants:
                drawn = ops if names else [op for op in ops if op[0] != "label"]
                img = render_preview(frame, self.pipeline.engine.polygon, drawn, header, self.s.preview_max_width)
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    with self.preview_cond:
                        self.previews[names] = buf.tobytes()
                        self.preview_cond.notify_all()

    def stop(self, wait: bool = True) -> None:
        self.stop_flag.set()
        self.source.interrupt()
        with self._preview_job_cond:
            self._preview_job_cond.notify_all()
        with self.slot.cond:
            self.slot.cond.notify_all()
        if wait:
            for th in self._threads:
                th.join(timeout=10)

    def _set_phase(self, phase: str) -> None:
        if phase != self.phase:
            self.phase = phase
            self.hooks.on_phase(self.id, phase)

    # ---- capture thread ----------------------------------------------------------
    def _capture_loop(self) -> None:
        wall0 = None
        count, rate_t0 = 0, time.monotonic()
        while not self.stop_flag.is_set():
            ok, frame, t = self.source.read()
            if not ok:
                if self.stop_flag.is_set():  # stop() interrupted the read; not a camera loss
                    break
                if self.source.is_file:
                    self.health.ended = True
                    break
                self._camera_lost()
                continue
            if self.source.is_file and self.realtime:
                wall0 = wall0 if wall0 is not None else time.monotonic() - t
                delay = wall0 + t - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            self.health.camera_available = True
            self.last_frame_wall = time.monotonic()
            if self.zoom is not None:
                frame, _ = self.zoom.apply(frame)
            if self.source.on_frame is None:
                self.evidence.push(t, frame)
            self.scene.update(t, frame, self.health, self._moving)
            with self.slot.cond:
                if self.slot.frame is not None and self.realtime:
                    self.health.dropped_frames += 1
                elif not self.realtime:
                    # Unpaced (as-fast-as-possible) mode: wait for the consumer instead of dropping.
                    while self.slot.frame is not None and not self.stop_flag.is_set():
                        self.slot.cond.wait(0.1)
                self.slot.frame, self.slot.t = frame, t
                self.slot.seq += 1
                self.slot.cond.notify_all()
            count += 1
            now = time.monotonic()
            if now - rate_t0 >= 1.0:
                self.health.capture_fps, count, rate_t0 = count / (now - rate_t0), 0, now
        # Free the device so the next session (or a snapshot) can open the camera.
        self.source.release()
        with self.slot.cond:
            self.slot.cond.notify_all()

    def _camera_lost(self) -> None:
        self.health.camera_available = False
        self.health.notes.append("camera read failed; reconnecting")
        self.evidence.flush_all("camera_failure")  # keep pre-event evidence
        while not self.stop_flag.is_set():
            time.sleep(self.s.health.reconnect_backoff_s)
            if self.source.open():
                self.health.reconnects += 1
                self.health.notes.append("camera reconnected; re-arm recommended")
                return

    # ---- inference thread --------------------------------------------------------
    def _inference_loop(self) -> None:
        try:
            self._run_inference()
        except Exception:
            log.exception("inference loop failed")
            self.health.notes.append("inference failed; see server log")
            self._set_phase("failed")
        finally:
            self.source.on_frame = None
            self.evidence.close()
            if self.phase not in ("failed",):
                self._set_phase("ended" if self.health.ended and not self.stop_flag.is_set() else "stopped")

    def _run_inference(self) -> None:
        last_seq, last_infer_t, last_preview_wall, last_tick_wall = 0, -1e9, 0.0, 0.0
        inf_count, inf_t0 = 0, time.monotonic()
        rate_n, rate_t0 = 0, None  # processed frames per second of *stream* time, for the trackers
        cap, preview_cap = self.s.inference_max_fps, self.s.preview_max_fps
        self._set_phase("warming_up")
        while not self.stop_flag.is_set():
            with self.slot.cond:
                while self.slot.seq == last_seq and not self.stop_flag.is_set():
                    if self.health.ended:
                        return
                    self.slot.cond.wait(0.25)
                    self.health.frame_age_s = time.monotonic() - self.last_frame_wall
                if self.stop_flag.is_set():
                    return
                frame, t, last_seq = self.slot.frame, self.slot.t, self.slot.seq
                self.slot.frame = None
                self.slot.cond.notify_all()
            # Optional cap, by stream timestamps so replays behave like live cadence.
            if cap > 0 and t - last_infer_t < 1.0 / cap - 1e-3:
                continue
            last_infer_t = t
            if self.pipeline is None:
                h, w = frame.shape[:2]
                # Starting guess for the trackers; corrected below from the measured cadence.
                rates = [f for f in (cap, self.source.fps) if f > 0]
                self.pipeline = Pipeline(self.id, self.s, self.detector, self.embedder, self.bank, (w, h),
                                         self.polygon, min(rates) if rates else None)
                self.start_t, rate_t0 = t, t
            rate_n += 1
            if t - rate_t0 >= 2.0:
                self.pipeline.set_rate(rate_n / (t - rate_t0))
                rate_n, rate_t0 = 0, t
            self.last_t = t
            self.health.frame_age_s = time.monotonic() - self.last_frame_wall
            self._handle_commands(t, frame)

            with self.model_lock:
                r = self.pipeline.process(frame, t, camera_ok=self.health.ok)
            self.health.inference_latency_ms = r.latency_ms
            inf_count += 1
            now = time.monotonic()
            if now - inf_t0 >= 2.0:
                self.health.inference_fps, inf_count, inf_t0 = inf_count / (now - inf_t0), 0, now

            self._moving = [p.box for p in r.persons] + [o.box for o in r.tracks]
            auto = self.s.events.auto_arm
            if self.phase == "warming_up" and t - self.start_t >= self.s.events.warmup_s:
                if auto:
                    self._arm(t, frame)
                else:
                    self._set_phase("ready")
            if self.health.shifted and self.phase == "armed":
                self.pipeline.engine.disarm()
                self._shifted_at = t
                self._set_phase("needs_rebaseline")
            elif auto and self.phase == "needs_rebaseline" and t - self._shifted_at >= self.s.health.rearm_after_s:
                self._arm(t, frame)  # re-learn the scene from the camera's new view

            for o in r.outputs:
                if o.kind == "event_opened":
                    self.evidence.request(o.data["id"], o.data["t_stream"], o.data.get("incident_opened_at"))
            if r.outputs:
                self.hooks.on_outputs(self.id, r.outputs, t)
            began = self.pipeline.engine.earliest_open_incident()
            self.evidence.hold_from = None if began is None else began - self.s.evidence.pre_s

            self.latest = (frame, {o.tracker_id: (o.box, o.category) for o in r.tracks})
            self._update_snapshot(r)
            sink = self.overlay_sink
            variants = [names for names, n in self.preview_viewers.items() if n > 0]
            watched = bool(variants) and (preview_cap <= 0 or now - last_preview_wall >= 1.0 / preview_cap)
            if sink is not None or watched:
                ops = self.pipeline.overlay(r, self.names)
                if sink is not None:
                    sink(overlay_message(ops, self.pipeline.engine.polygon, self.pipeline.frame_size, t))
                if watched:
                    last_preview_wall = now
                    header = f"{self.phase}  t={t:6.1f}s  {'OK' if self.health.ok else 'CAMERA ISSUE'}"
                    # Drawing and encoding happen on the preview thread; only the overlay is taken here.
                    with self._preview_job_cond:
                        self._preview_job = (frame, ops, header, variants)
                        self._preview_job_cond.notify()
            if now - last_tick_wall >= 0.5:
                last_tick_wall = now
                self.hooks.on_tick(self.id, self.snapshot)

    def set_bank(self, bank: ReferenceBank, product_names: dict[str, str]) -> None:
        """Swap in an updated reference bank (e.g. after teaching) without restarting the session."""
        with self.model_lock:
            self.bank = bank
            self.names.update(product_names)
            if self.pipeline is not None:
                self.pipeline.bank = bank

    def _handle_commands(self, t: float, frame: np.ndarray) -> None:
        while self.commands:
            cmd = self.commands.pop(0)
            if cmd == "arm" and self.phase in ("ready", "armed", "needs_rebaseline"):
                self._arm(t, frame)

    def _arm(self, t: float, frame: np.ndarray) -> None:
        """Take what is in place now as the baseline, and this view as the camera's reference."""
        self.health.shifted = False
        self.scene.set_reference(frame, self._moving, t)
        outs = self.pipeline.engine.arm(t)
        if outs:
            self.hooks.on_outputs(self.id, outs, t)
        self._set_phase("armed")

    def _update_snapshot(self, r: FrameResult) -> None:
        reg = self.pipeline.registry
        eng = {e["instance_id"]: e for e in self.pipeline.engine.snapshot()}
        insts = []
        for i in r.instances:
            st = reg.instances[i.instance_id]
            insts.append({**eng.get(i.instance_id, {}), "instance_id": i.instance_id, "product_id": i.product_id,
                          "measured": i.measured, "box": [round(v, 1) for v in i.box],
                          "last_observed_at": round(i.last_observed_at, 3),
                          "uncertainty_px": round(i.uncertainty_px, 1),
                          "tracker_id": i.tracker_id, "tracker_history": list(st.tracker_history)})
        self.snapshot = {"session_id": self.id, "phase": self.phase, "t": round(r.t, 3),
                         "armed": self.pipeline.engine.armed, "suspended": self.pipeline.engine.suspended,
                         "instances": insts,
                         "tracks": [{**tv, "in_area": self.pipeline.engine.in_area(tv["box"])}
                                    for tv in reg.track_views(r.t)],
                         "persons": [{"id": f"person-{p.tracker_id}", "box": [round(v, 1) for v in p.box]}
                                     for p in r.persons],
                         "health": self.health.as_dict()}
