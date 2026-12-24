"""Reference-photo enrollment: prominent-object extraction and cached embeddings.

The detector locates the declared product in each reference photo so the room
or desk background is not embedded as the product's defining feature. When the
extraction is not clearly reliable the image is marked needs_crop instead.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.models import Box, box_area, box_center
from app.vision.detector import Detector
from app.vision.embedder import Embedder
from app.vision.quality import crop

MIN_AREA_FRAC = 0.02
RIVAL_RATIO = 0.7
# Rival candidates this similar to the best one (appearance, cosine) are copies of the same
# product, e.g. two of the same bottle in one photo: any of them is a good reference.
# Measured on DINOv2-S: copies 0.90-0.99, a different bottle 0.31.
COPY_SIM = 0.8


@dataclass
class Extraction:
    box: Box | None
    status: str  # "ok" | "needs_crop"
    reason: str = ""


def extract_reference(image: np.ndarray, detector: Detector, compatible: set[str],
                      embedder: Embedder | None = None) -> Extraction:
    h, w = image.shape[:2]
    cands = [d for d in detector.detect(image) if d.category in compatible]
    if not cands:
        return Extraction(None, "needs_crop", "no detection of the declared category")

    def score(d) -> float:
        cx, cy = box_center(d.box)
        centrality = 1.0 - min(1.0, (((cx - w / 2) / w) ** 2 + ((cy - h / 2) / h) ** 2) ** 0.5 * 1.4)
        return d.conf * (box_area(d.box) / (w * h)) ** 0.5 * (0.5 + 0.5 * centrality)

    cands.sort(key=score, reverse=True)
    best = cands[0]
    if box_area(best.box) / (w * h) < MIN_AREA_FRAC:
        return Extraction(None, "needs_crop", "detected object is too small; use a closer photo")
    rivals = [d for d in cands[1:] if score(d) > RIVAL_RATIO * score(best)]
    if rivals:
        if embedder is None or not _all_copies(image, best, rivals, embedder):
            return Extraction(None, "needs_crop", "several different objects; photograph one item alone")
        return Extraction(best.box, "ok", f"{len(rivals) + 1} copies in the photo; used the clearest")
    return Extraction(best.box, "ok")


def _all_copies(image: np.ndarray, best, rivals, embedder: Embedder) -> bool:
    embs = embedder.embed([crop(image, d.box) for d in [best, *rivals]])
    return all(float(embs[0] @ e) >= COPY_SIM for e in embs[1:])


def save_crop(image: np.ndarray, box: Box, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), crop(image, box, pad=0.06), [cv2.IMWRITE_JPEG_QUALITY, 95])


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def version_slug(version: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", version)


def embed_references(crop_paths: list[Path], embedder: Embedder, cache_dir: Path) -> np.ndarray:
    """Embed crops, caching per (encoder version, crop content)."""
    cache = cache_dir / version_slug(embedder.version)
    cache.mkdir(parents=True, exist_ok=True)
    out: list[np.ndarray | None] = []
    todo: list[tuple[int, Path, np.ndarray]] = []
    for i, p in enumerate(crop_paths):
        f = cache / f"{file_sha256(p)}.npy"
        if f.exists():
            out.append(np.load(f))
        else:
            out.append(None)
            todo.append((i, f, cv2.imread(str(p))))
    if todo:
        embs = embedder.embed([img for _, _, img in todo])
        for (i, f, _), e in zip(todo, embs):
            np.save(f, e)
            out[i] = e
    return np.stack(out) if out else np.zeros((0, 1), np.float32)
