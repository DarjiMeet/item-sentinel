"""Crop extraction and quality gating.

Blur variance is only one signal and is unreliable on textureless objects, so
quality is a conjunction of size, sharpness, frame-edge clipping and a
person-overlap occlusion hint: how much of the object a person covers, by their
outline when the detector gives one (else by their box).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from app.config import QualityCfg
from app.models import Box, PersonObs, overlap_fraction


@dataclass
class CropQuality:
    ok: bool
    width: float
    height: float
    blur: float
    edge_clipped: bool
    occlusion: float
    reasons: list[str] = field(default_factory=list)


def crop(frame: np.ndarray, box: Box, pad: float = 0.04) -> np.ndarray:
    h, w = frame.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    x1 = int(max(0, box[0] - pad * bw))
    y1 = int(max(0, box[1] - pad * bh))
    x2 = int(min(w, box[2] + pad * bw))
    y2 = int(min(h, box[3] + pad * bh))
    return frame[y1:y2, x1:x2]


def blur_variance(img: np.ndarray, max_side: int = 128) -> float:
    if img.size == 0:
        return 0.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    # Shrink large crops so the statistic is comparable across sizes, keeping the aspect
    # ratio. Never enlarge: upscaling a small crop smears it and would read as blur.
    scale = max_side / max(gray.shape[:2])
    if scale < 1:
        gray = cv2.resize(gray, (max(1, round(gray.shape[1] * scale)), max(1, round(gray.shape[0] * scale))),
                          interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def person_cover(box: Box, person: PersonObs) -> float:
    """Fraction of `box` a person covers. A person's box also spans their arms' reach and the
    background between them, so someone standing next to an item "covers" it by box alone;
    their outline says what they really do cover (a hand on it, a body in front of it)."""
    if person.outline is None:
        return overlap_fraction(box, person.box)
    if overlap_fraction(box, person.box) == 0.0:
        return 0.0
    x1, y1 = int(box[0]), int(box[1])
    w, h = max(1, int(np.ceil(box[2])) - x1), max(1, int(np.ceil(box[3])) - y1)
    canvas = np.zeros((h, w), np.uint8)
    cv2.fillPoly(canvas, [np.round(person.outline - (x1, y1)).astype(np.int32)], 1)
    return float(canvas.mean())


def assess(frame: np.ndarray, box: Box, persons: list[PersonObs], cfg: QualityCfg) -> CropQuality:
    h, w = frame.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    reasons: list[str] = []
    if bw * bh < cfg.min_crop_area_px or min(bw, bh) < cfg.min_side_px:
        reasons.append("too_small")
    m = cfg.edge_margin_px
    edge = box[0] <= m or box[1] <= m or box[2] >= w - m or box[3] >= h - m
    if edge:
        reasons.append("edge_clipped")
    blur = blur_variance(crop(frame, box, pad=0.0)) if not reasons else 0.0
    if not reasons and blur < cfg.min_blur_var:
        reasons.append("blurry")
    occ = max((person_cover(box, p) for p in persons), default=0.0)
    if occ > cfg.max_person_overlap:
        reasons.append("possibly_occluded")
    return CropQuality(not reasons, bw, bh, blur, edge, occ, reasons)
