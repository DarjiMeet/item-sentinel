"""Frame sources and camera-health monitoring.

Timestamps: recorded files use the frame index / container FPS, so replays are
deterministic; live sources (browser camera, USB webcam, RTSP) use a monotonic clock.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from app.config import HealthCfg

# Session source for a camera on the dashboard's device, streamed in by the browser.
BROWSER_SOURCE = "browser"


@dataclass(frozen=True)
class Zoom:
    """The part of the camera view a session works on: the marked region plus a margin.
    Detection, tracking, previews and evidence all use this zoomed frame, so objects get
    more pixels and less of the view has to be streamed."""

    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels of `frame`
    frame: tuple[int, int]  # width, height of the full view the box was drawn on

    @classmethod
    def parse(cls, data: dict) -> "Zoom":
        """From {"box": [x1, y1, x2, y2], "frame": [w, h]}; the box is clamped to the view and
        made even-sized (video encoders need even dimensions)."""
        fw, fh = (int(v) for v in data["frame"])
        x1, y1, x2, y2 = (float(v) for v in data["box"])
        x1, y1 = max(0, int(x1)) // 2 * 2, max(0, int(y1)) // 2 * 2
        x2, y2 = min(fw, int(round(x2))), min(fh, int(round(y2)))
        x2, y2 = x1 + (x2 - x1) // 2 * 2, y1 + (y2 - y1) // 2 * 2
        if fw <= 0 or fh <= 0 or x2 - x1 < 32 or y2 - y1 < 32:
            raise ValueError("zoom region must be at least 32x32 pixels inside the view")
        return cls((x1, y1, x2, y2), (fw, fh))

    @property
    def size(self) -> tuple[int, int]:
        return self.box[2] - self.box[0], self.box[3] - self.box[1]

    def apply(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        """The zoomed part of a full view, always `size` big. A frame that is already that
        size (the browser crops before streaming) passes through. Returns (frame, cropped)."""
        h, w = frame.shape[:2]
        zw, zh = self.size
        if (w, h) == (zw, zh):
            return frame, False
        kx, ky = w / self.frame[0], h / self.frame[1]  # the view may arrive at another resolution
        x1, y1, x2, y2 = (round(self.box[0] * kx), round(self.box[1] * ky),
                          round(self.box[2] * kx), round(self.box[3] * ky))
        out = frame[y1:y2, x1:x2]
        if out.shape[:2] != (zh, zw):
            out = cv2.resize(out, (zw, zh), interpolation=cv2.INTER_AREA if kx > 1 else cv2.INTER_LINEAR)
        return np.ascontiguousarray(out), True

    def to_zoomed(self, points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(x - self.box[0], y - self.box[1]) for x, y in points]

def parse_source(source: str) -> int | str:
    s = source.strip()
    if s.isdigit():
        return int(s)
    if s.startswith("/dev/video") and s[len("/dev/video"):].isdigit():
        return int(s[len("/dev/video"):])
    return s


class FrameSource:
    # Receives (t, jpeg) for every frame as it arrives, for sources that deliver JPEG (PushSource).
    on_frame: Callable[[float, bytes], None] | None = None

    def __init__(self, source: str):
        self.raw = source
        self.src = parse_source(source)
        self.is_file = isinstance(self.src, str) and Path(self.src).exists()
        self.cap: cv2.VideoCapture | None = None
        self.fps = 0.0
        self.size = (0, 0)
        self.frame_idx = 0
        self._t0: float | None = None

    def open(self) -> bool:
        self.release()
        self.cap = cv2.VideoCapture(self.src)
        if not self.cap.isOpened():
            return False
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 0.0
        if self.is_file and self.fps <= 0:
            self.fps = 30.0
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        return True

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        if self.cap is None:
            return False, None, 0.0
        ok, frame = self.cap.read()
        if not ok:
            return False, None, 0.0
        if self.is_file:
            t = self.frame_idx / self.fps
            self.frame_idx += 1
        else:
            now = time.monotonic()
            if self._t0 is None:
                self._t0 = now
            t = now - self._t0
        if self.size == (0, 0):
            self.size = (frame.shape[1], frame.shape[0])
        return True, frame, t

    def interrupt(self) -> None:
        """Wake a blocked read() from another thread. No-op: OpenCV reads return on their own."""

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def grab_snapshot(source: str) -> np.ndarray | None:
    fs = FrameSource(source)
    if not fs.open():
        return None
    try:
        for _ in range(5):  # webcams often return dark first frames
            ok, frame, _ = fs.read()
            if ok and (fs.is_file or frame.mean() > 5):
                return frame
        return frame if ok else None
    finally:
        fs.release()


class PushSource:
    """Frames pushed in from outside: a camera on the dashboard's device, streamed by the
    browser as JPEG messages over WebSocket. Same interface as FrameSource.

    Only the newest pushed frame is kept, so a slow consumer drops frames instead of
    falling behind. Timestamps are the monotonic receive time.
    """

    is_file = False
    fps = 0.0  # unknown up front; the worker measures the real rate

    def __init__(self, source: str = BROWSER_SOURCE, first_frame_timeout_s: float = 15.0,
                 frame_timeout_s: float = 2.0):
        self.raw = source
        self.size = (0, 0)
        self.first_frame_timeout_s, self.frame_timeout_s = first_frame_timeout_s, frame_timeout_s
        self.client_connected = False
        self._cond = threading.Condition()
        self._pending: tuple[bytes, float] | None = None
        self._frames = 0
        # Receives (t, jpeg) for every pushed frame as it arrives, before read() may skip it.
        self.on_frame: Callable[[float, bytes], None] | None = None
        self._opened = self._closed = False
        self._t0: float | None = None

    def open(self) -> bool:
        # The first open succeeds at once: the browser connects right after the session
        # starts. After a loss, the source counts as reopened once frames arrive again.
        with self._cond:
            first, self._opened, self._closed = not self._opened, True, False
            return first or self._pending is not None

    def push(self, jpeg: bytes) -> bool:
        """Called from the WebSocket handler. False once the session has ended."""
        with self._cond:
            if self._closed:
                return False
            now = time.monotonic()
            if self._t0 is None:
                self._t0 = now
            t = now - self._t0
            self._pending = (jpeg, t)
            self._cond.notify_all()
        if self.on_frame is not None:
            self.on_frame(t, jpeg)
        return True

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        while True:
            timeout = self.frame_timeout_s if self._frames else self.first_frame_timeout_s
            with self._cond:
                if not self._cond.wait_for(lambda: self._pending is not None or self._closed, timeout):
                    return False, None, 0.0
                if self._closed:
                    return False, None, 0.0
                data, t = self._pending
                self._pending = None
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:  # skip a corrupt message rather than report a camera loss
                break
        self._frames += 1
        if self.size == (0, 0):
            self.size = (frame.shape[1], frame.shape[0])
        return True, frame, t

    def interrupt(self) -> None:
        self.release()

    def release(self) -> None:
        with self._cond:
            self._closed = True
            self._pending = None
            self._cond.notify_all()


def open_source(source: str) -> FrameSource | PushSource:
    return PushSource(source) if source.strip() == BROWSER_SOURCE else FrameSource(source)


@dataclass
class Health:
    camera_available: bool = False
    frozen: bool = False
    shifted: bool = False
    ended: bool = False
    capture_fps: float = 0.0
    inference_fps: float = 0.0
    frame_age_s: float = 0.0
    dropped_frames: int = 0
    inference_latency_ms: float = 0.0
    reconnects: int = 0
    device: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.camera_available and not self.frozen and not self.shifted

    def as_dict(self) -> dict:
        return {"ok": self.ok, "camera_available": self.camera_available, "frozen": self.frozen,
                "shifted": self.shifted, "ended": self.ended, "capture_fps": round(self.capture_fps, 1),
                "inference_fps": round(self.inference_fps, 2), "frame_age_s": round(self.frame_age_s, 2),
                "dropped_frames": self.dropped_frames,
                "inference_latency_ms": round(self.inference_latency_ms, 1), "reconnects": self.reconnects,
                "device": self.device, "notes": self.notes[-5:]}


class SceneMonitor:
    """Detects frozen frames (live sources only) and camera movement relative to the
    reference view taken when monitoring starts.

    Movement is judged from background features only: ORB keypoints matched between the
    reference and the current view, outside every box where a person or object was seen,
    with one camera motion (shift + rotation + zoom) fitted by RANSAC. The view counts as
    moved only when most matched background points agree on a motion that displaces the
    frame corners by more than `shift_frac` of its width, for `shift_s`. People walking
    through, lighting and focus changes don't move the background, so they never count.
    """

    WIDTH = 320  # analysis width (px)
    # Checked at most this often (s): plenty for multi-second judgements, and cheap per frame.
    INTERVAL = 0.1
    MOVE_CHECK_S = 0.5
    MIN_INLIERS = 15
    # A steady view's reference is renewed this often (s), so slow lighting changes over the
    # day never make it unrecognizable.
    REFRESH_S = 120.0

    def __init__(self, cfg: HealthCfg, detect_frozen: bool):
        self.cfg = cfg
        self.detect_frozen = detect_frozen
        self.prev: np.ndarray | None = None
        self.still_since: float | None = None
        self.reference: tuple | None = None  # (keypoint xy array, descriptors)
        self.reference_t = 0.0
        self.shift_since: float | None = None
        self.last_shift_check = -1e9
        self.last_update = -1e9
        self.scale = 1.0
        self.size = (0, 0)
        self.orb = cv2.ORB_create(nfeatures=800, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def _gray(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        self.scale, self.size = w / self.WIDTH, (w, h)
        small = cv2.resize(frame, (self.WIDTH, max(1, round(h / self.scale))), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def _features(self, gray: np.ndarray, exclude) -> tuple | None:
        mask = np.full(gray.shape, 255, np.uint8)
        for b in exclude or ():
            pw, ph = (b[2] - b[0]) * 0.1, (b[3] - b[1]) * 0.1
            x1, y1 = int(max(0, (b[0] - pw) / self.scale)), int(max(0, (b[1] - ph) / self.scale))
            x2, y2 = int((b[2] + pw) / self.scale) + 1, int((b[3] + ph) / self.scale) + 1
            mask[y1:y2, x1:x2] = 0
        kps, des = self.orb.detectAndCompute(gray, mask)
        if des is None or len(kps) < self.MIN_INLIERS:
            return None
        return np.float32([k.pt for k in kps]), des

    def set_reference(self, frame: np.ndarray, exclude=None, t: float = 0.0) -> None:
        self.reference = self._features(self._gray(frame), exclude)
        self.reference_t = t
        self.shift_since = None

    def _motion_px(self, gray: np.ndarray, exclude) -> float | None:
        """How far the background moved since the reference: the largest displacement of a frame
        corner in full-frame pixels. None when there isn't enough agreeing evidence to judge."""
        cur = self._features(gray, exclude)
        if cur is None or self.reference is None:
            return None
        matches = self.matcher.match(self.reference[1], cur[1])
        if len(matches) < self.MIN_INLIERS:
            return None
        src = self.reference[0][[m.queryIdx for m in matches]]
        dst = cur[0][[m.trainIdx for m in matches]]
        M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if M is None or int(inliers.sum()) < max(self.MIN_INLIERS, 0.3 * len(matches)):
            return None
        h, w = gray.shape
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        moved = corners @ M[:, :2].T + M[:, 2] - corners
        return float(np.hypot(moved[:, 0], moved[:, 1]).max() * self.scale)

    def update(self, t: float, frame: np.ndarray, health: Health, exclude=None) -> None:
        """`exclude`: boxes (full-frame px) of people and objects, which may move on their own."""
        if t - self.last_update < self.INTERVAL:
            return
        self.last_update = t
        gray = self._gray(frame)
        if self.detect_frozen and self.prev is not None:
            # A frozen feed repeats the same image exactly; any live sensor differs a little.
            if float(cv2.absdiff(gray, self.prev).mean()) < self.cfg.frozen_diff:
                self.still_since = self.still_since if self.still_since is not None else t
                health.frozen = t - self.still_since >= self.cfg.frozen_s
            else:
                self.still_since, health.frozen = None, False
        self.prev = gray
        if self.reference is None or t - self.last_shift_check < self.MOVE_CHECK_S:
            return
        self.last_shift_check = t
        px = self._motion_px(gray, exclude)
        if px is None:  # not enough background in view to tell; judge again later
            return
        if px > self.cfg.shift_frac * self.size[0]:
            self.shift_since = self.shift_since if self.shift_since is not None else t
            if t - self.shift_since >= self.cfg.shift_s and not health.shifted:
                health.shifted = True
                health.notes.append(f"camera view moved (~{px:.0f}px); re-learning the scene")
        else:
            self.shift_since = None
            if px < 0.25 * self.cfg.shift_frac * self.size[0] and t - self.reference_t >= self.REFRESH_S:
                self.set_reference(frame, exclude, t)
