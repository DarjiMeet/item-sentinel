"""Adapter over the Ultralytics ByteTrack implementation (pinned ultralytics==8.4.193).

Persons and products use independent tracker instances so a person box can never
be associated with a product track. A fresh adapter is created per session or
replay; no tracker state is shared across cameras.

Only detections matched in the current frame are returned, each with its raw
detection box (not the Kalman estimate), so downstream code can treat every
returned track as an actual measurement.
"""
from __future__ import annotations

from argparse import Namespace
from dataclasses import dataclass

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker

from app.config import TrackingCfg
from app.models import Detection


@dataclass
class _Dets:
    """The Boxes-like input BYTETracker expects: conf/xywh/cls arrays with boolean indexing."""

    conf: np.ndarray
    xywh: np.ndarray
    cls: np.ndarray

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask: np.ndarray) -> _Dets:
        return _Dets(self.conf[mask], self.xywh[mask], self.cls[mask])


class ByteTrackAdapter:
    def __init__(self, cfg: TrackingCfg, inference_fps: float):
        # ByteTrack counts frames; convert the time buffer using the inference cadence.
        self.track_buffer_s = cfg.track_buffer_s
        args = Namespace(track_high_thresh=cfg.track_high_thresh, track_low_thresh=cfg.track_low_thresh,
                         new_track_thresh=cfg.new_track_thresh, match_thresh=cfg.match_thresh,
                         track_buffer=self._frames(inference_fps), fuse_score=True)
        self.tracker = BYTETracker(args)

    def _frames(self, inference_fps: float) -> int:
        return max(1, round(inference_fps * self.track_buffer_s))

    def set_rate(self, inference_fps: float) -> None:
        """Re-derive the lost-track buffer (in frames) from the measured inference rate."""
        self.tracker.max_frames_lost = self._frames(inference_fps)

    def update(self, dets: list[Detection]) -> list[tuple[int, Detection]]:
        if dets:
            xyxy = np.array([d.box for d in dets], dtype=np.float32)
            xywh = np.column_stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2,
                                    xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]])
            conf = np.array([d.conf for d in dets], dtype=np.float32)
        else:
            xywh = np.zeros((0, 4), dtype=np.float32)
            conf = np.zeros((0,), dtype=np.float32)
        out = self.tracker.update(_Dets(conf, xywh, np.zeros_like(conf)))
        return [(int(row[4]), dets[int(row[7])]) for row in out]
