"""Rolling evidence buffer and asynchronous clip writer.

Frames are stored JPEG-compressed, bounded by both time and bytes. An alert is often raised
well after the moment that matters: an item taken behind a person is only declared gone once
its spot has been seen clear for a while. So a clip covers from pre_s before the incident
began (the item last seen in place, or first moved) to post_s after the alert, and while an
incident is open the buffer keeps footage back to its start (see hold_from). Clips are
written once the post-alert footage exists, or immediately with whatever is available when
the camera fails or the session stops.
"""
from __future__ import annotations

import logging
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from app.config import EvidenceCfg

log = logging.getLogger(__name__)


@dataclass
class ClipRequest:
    event_id: str
    t_start: float
    t_moment: float  # when it happened: the thumbnail shows this moment
    t_end: float
    path: Path
    thumb_path: Path


# event_id, status, clip, thumb, moment_s (where in the clip, in seconds, the incident began)
ClipCallback = Callable[[str, str, Path | None, Path | None, float | None], None]


class EvidenceRecorder:
    def __init__(self, cfg: EvidenceCfg, out_dir: Path, on_done: ClipCallback):
        self.cfg = cfg
        self.out_dir = out_dir
        self.on_done = on_done
        self.frames: deque[tuple[float, bytes]] = deque()
        self.bytes = 0
        self.pending: list[ClipRequest] = []
        self.last_push = -1e9
        # Keep footage from this stream time on (the start of the oldest open incident, less
        # pre_s), beyond the usual pre_s + post_s. Set by the session worker.
        self.hold_from: float | None = None
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clip-writer")

    def push(self, t: float, frame: np.ndarray) -> None:
        """A decoded frame (recorded video, USB or RTSP camera): stored JPEG-encoded."""
        if self.cfg.fps > 0 and t - self.last_push < 1.0 / self.cfg.fps:
            self._flush_due(t)
            return
        if 0 < self.cfg.max_width < frame.shape[1]:
            k = self.cfg.max_width / frame.shape[1]
            frame = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.jpeg_quality])
        if ok:
            self._store(t, buf.tobytes())

    def push_jpeg(self, t: float, jpeg: bytes) -> None:
        """A frame as a source delivered it, already JPEG (the browser camera): stored as is, as
        it arrives, so every received frame is kept even when processing skips some. Clips are
        scaled to max_width when written."""
        if self.cfg.fps > 0 and t - self.last_push < 1.0 / self.cfg.fps:
            self._flush_due(t)
            return
        self._store(t, jpeg)

    def _store(self, t: float, data: bytes) -> None:
        self.last_push = t
        with self.lock:
            self.frames.append((t, data))
            self.bytes += len(data)
            keep_from = min([t - self.cfg.pre_s - self.cfg.post_s]
                            + [r.t_start for r in self.pending]
                            + ([self.hold_from] if self.hold_from is not None else []))
            keep_from = max(keep_from, t - self.cfg.max_clip_s)
            while self.frames and (self.frames[0][0] < keep_from or self.bytes > self.cfg.max_buffer_bytes):
                self.bytes -= len(self.frames.popleft()[1])
        self._flush_due(t)

    def request(self, event_id: str, t_event: float, t_incident: float | None = None) -> None:
        """Clip for an alert raised at t_event about an incident that began at t_incident."""
        moment = t_event if t_incident is None else min(t_incident, t_event)
        end = t_event + self.cfg.post_s
        start = max(moment - self.cfg.pre_s, end - self.cfg.max_clip_s)
        safe = event_id.replace(":", "_")
        with self.lock:
            self.pending.append(ClipRequest(event_id, start, moment, end,
                                            self.out_dir / f"{safe}.mp4", self.out_dir / f"{safe}.jpg"))

    def flush_all(self, reason: str = "flush") -> None:
        """Write every pending clip with the frames available now (camera failure / stop)."""
        with self.lock:
            reqs, self.pending = self.pending, []
        for r in reqs:
            self._submit(r)

    def close(self) -> None:
        self.flush_all()
        self.pool.shutdown(wait=True)

    def _flush_due(self, t: float) -> None:
        with self.lock:
            due = [r for r in self.pending if r.t_end <= t]
            if due:
                self.pending = [r for r in self.pending if r.t_end > t]
        for r in due:
            self._submit(r)

    def _submit(self, r: ClipRequest) -> None:
        with self.lock:
            frames = [(ft, d) for ft, d in self.frames if r.t_start <= ft <= r.t_end]
        try:
            self.pool.submit(self._write, r, frames)
        except RuntimeError:  # closed: the session already ended
            log.warning("clip for %s requested after the recorder closed", r.event_id)

    def _dir_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.out_dir.glob("*") if p.is_file())

    def _write(self, r: ClipRequest, frames: list[tuple[float, bytes]]) -> None:
        try:
            if not frames:
                self.on_done(r.event_id, "no_footage", None, None, None)
                return
            self.out_dir.mkdir(parents=True, exist_ok=True)
            if self._dir_bytes() > self.cfg.clips_budget_bytes:
                self.on_done(r.event_id, "skipped_budget", None, None, None)
                return
            i = min(range(len(frames)), key=lambda k: abs(frames[k][0] - r.t_moment))
            r.thumb_path.write_bytes(frames[i][1])
            write_mp4(r.path, frames, self.cfg.max_width)
            # The clip runs in real time from its first frame, so this is where the moment is.
            self.on_done(r.event_id, "ready", r.path, r.thumb_path, round(max(0.0, r.t_moment - frames[0][0]), 2))
        except Exception:  # never let evidence writing crash inference
            log.exception("clip write failed for %s", r.event_id)
            self.on_done(r.event_id, "failed", None, r.thumb_path if r.thumb_path.exists() else None, None)


def write_mp4(path: Path, frames: list[tuple[float, bytes]], max_width: int = 0, max_fps: float = 30.0) -> float:
    """H.264/yuv420p MP4 (browser-playable) via the bundled ffmpeg binary. Returns its frame rate.

    Frames are placed by their timestamps on a constant-rate timeline: through a gap the last
    frame is held, and when frames come faster than max_fps the extras are left out. So a clip
    plays at real speed and second k of it is stream time frames[0] + k, however unevenly the
    frames arrived. Frames are decoded one at a time, never all at once."""
    import imageio_ffmpeg

    def decode(data: bytes) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

    ts = [t for t, _ in frames]
    gaps = np.diff(ts)
    typical = float(np.median(gaps[gaps > 0])) if (gaps > 0).any() else 1.0 / max_fps
    fps = float(min(max_fps, max(1.0, round(1.0 / typical))))
    first = decode(frames[0][1])
    h, w = first.shape[:2]
    if 0 < max_width < w:
        w, h = max_width, round(h * max_width / w)
    w2, h2 = w - w % 2, h - h % 2
    writer = imageio_ffmpeg.write_frames(str(path), (w2, h2), fps=fps, codec="libx264", quality=None,
                                         pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1,
                                         output_params=["-crf", "28", "-preset", "veryfast",
                                                        "-movflags", "+faststart"])
    writer.send(None)
    i, shown, rgb = 0, -1, None
    for k in range(int((ts[-1] - ts[0]) * fps) + 1):
        tick = ts[0] + k / fps
        while i + 1 < len(frames) and ts[i + 1] <= tick + 0.5 / fps:
            i += 1
        if i != shown:
            img = first if i == 0 else decode(frames[i][1])
            if img is None:
                continue
            if img.shape[:2] != (h2, w2):
                img = cv2.resize(img, (w2, h2), interpolation=cv2.INTER_AREA)
            rgb, shown = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), i
        if rgb is not None:
            writer.send(rgb)
    writer.close()
    return fps
