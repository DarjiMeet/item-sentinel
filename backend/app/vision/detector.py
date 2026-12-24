"""Candidate detection adapters.

The detector only *proposes* regions. Catalog identity comes from the matcher;
an object the detector never proposes cannot be recognized.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

import numpy as np

from app.models import Detection, box_iou

PERSON = "person"
MAX_PROMPT_LEN = 60


class Detector(Protocol):
    categories: set[str]

    def detect(self, frame: np.ndarray) -> list[Detection]: ...


def normalize_prompt(text: str) -> str:
    """Canonical form of a product's "what is it" description: lowercase, single-spaced."""
    return re.sub(r"\s+", " ", text).strip().lower()


def prompt_error(prompt: str) -> str | None:
    if not prompt:
        return "describe what the item is, e.g. 'stapler' or 'blue water bottle'"
    if len(prompt) > MAX_PROMPT_LEN:
        return f"keep the description under {MAX_PROMPT_LEN} characters"
    if prompt == PERSON:
        return "people are tracked separately and can't be a product"
    return None


def is_open_vocabulary(weights: str | Path) -> bool:
    return "yoloe" in Path(weights).name.lower()


def one_box_per_object(dets: list[Detection], iou: float = 0.6) -> list[Detection]:
    """With overlapping prompts ("bottle", "water bottle", "book") the detector can box one
    object twice under different labels; keep the most confident. People are left alone,
    and an object held by or in front of a person is a different box, so it survives."""
    keep: list[Detection] = []
    for d in sorted(dets, key=lambda d: -d.conf):
        if d.category != PERSON and any(k.category != PERSON and box_iou(d.box, k.box) > iou for k in keep):
            continue
        keep.append(d)
    return keep


def _detections(r) -> list[Detection]:
    boxes = r.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    outlines = _person_outlines(r, [i for i, k in enumerate(cls) if r.names[k] == PERSON])
    return [Detection(tuple(map(float, b)), float(c), r.names[k], outlines.get(i))
            for i, (b, c, k) in enumerate(zip(xyxy, conf, cls))]


def _person_outlines(r, idx: list[int]) -> dict[int, np.ndarray]:
    """A segmentation checkpoint also outlines each object. People's outlines tell what they
    really cover, which their box (arms, background and all) overstates. Only people's are
    traced (in frame pixels), as tracing costs CPU per object."""
    masks = getattr(r, "masks", None)
    if masks is None or not idx:
        return {}
    from ultralytics.utils import ops

    data = masks.data[idx]
    segs = ops.masks2segments(data)
    return {i: ops.scale_coords(data.shape[1:], seg, masks.orig_shape, normalize=False)
            for i, seg in zip(idx, segs) if len(seg) >= 3}


class YoloeDetector:
    """Open-vocabulary YOLOE: detects person, the base vocabulary and each product's
    description, all from text. The vocabulary can change while running."""

    def __init__(self, weights: str, text_encoder: str, base_vocabulary: list[str], imgsz: int = 640,
                 conf: float = 0.25, device: str = "cpu"):
        import torch
        from ultralytics import YOLOE
        from ultralytics.nn.text_model import MobileCLIPTS

        self.model = YOLOE(weights).to(device)
        # Pre-load the text encoder from models/ so changing the vocabulary never downloads.
        self.model.model.clip_model = MobileCLIPTS(torch.device(device), weight=text_encoder)
        self.device, self.imgsz, self.conf = device, imgsz, conf
        self.base = [normalize_prompt(c) for c in base_vocabulary]
        self.names: list[str] = []
        self.categories: set[str] = set()
        self.set_vocabulary([])

    def set_vocabulary(self, prompts: list[str]) -> None:
        """Look for person, the base vocabulary and these product descriptions. Not thread-safe
        with detect(); callers hold the model lock."""
        wanted = [*self.base, *(normalize_prompt(p) for p in prompts)]
        names = [PERSON, *dict.fromkeys(n for n in wanted if n and n != PERSON)]
        if names == self.names:
            return
        self.model.set_classes(names, self.model.model.get_text_pe(names, cache_clip_model=True))
        self.names = names
        self.categories = set(names) - {PERSON}

    def detect(self, frame: np.ndarray) -> list[Detection]:
        # The checkpoint is a segmentation model: people come with outlines (see _detections).
        # Measured on an RTX 2070: 27.0 ms per frame with masks, 25.7 ms without.
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, agnostic_nms=True, device=self.device,
                               verbose=False)[0]
        return one_box_per_object(_detections(r))


class YoloDetector:
    """Closed-set Ultralytics YOLO restricted to person + the base vocabulary it knows."""

    def __init__(self, weights: str, categories: list[str], imgsz: int = 640, conf: float = 0.25,
                 device: str = "cpu"):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.device = device
        names: dict[int, str] = self.model.names
        wanted = set(categories) | {PERSON}
        self.class_ids = [i for i, n in names.items() if n in wanted]
        self.categories = {names[i] for i in self.class_ids} - {PERSON}
        self.imgsz = imgsz
        self.conf = conf

    def detect(self, frame: np.ndarray) -> list[Detection]:
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, classes=self.class_ids,
                               device=self.device, verbose=False)[0]
        return _detections(r)
