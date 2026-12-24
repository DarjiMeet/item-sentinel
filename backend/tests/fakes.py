"""Deterministic stand-ins for the detector and encoder, plus a synthetic video maker.

ColorBlobDetector proposes saturated colored rectangles as "bottle" and pure black
rectangles as "person". HueEmbedder embeds a crop as its hue histogram, so red and
blue blocks are distinguishable and a green block is an unknown object.
These exercise tracking, identity and event logic; they say nothing about real
recognition quality.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.models import Detection
from app.vision.embedder import l2_normalize

COLORS = {"red": (30, 30, 220), "blue": (220, 60, 30), "green": (40, 200, 40)}


class ColorBlobDetector:
    categories = {"bottle"}

    def detect(self, frame: np.ndarray) -> list[Detection]:
        out = []
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        sat = cv2.inRange(hsv, (0, 120, 80), (180, 255, 255))
        dark = cv2.inRange(frame, (0, 0, 0), (12, 12, 12))
        for mask, cat in ((sat, "bottle"), (dark, "person")):
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            for i in range(1, n):
                x, y, w, h, area = stats[i]
                if area >= 150:
                    out.append(Detection((float(x), float(y), float(x + w), float(y + h)), 0.9, cat))
        return out


class HueEmbedder:
    version = "hue-hist-test"

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        feats = []
        for c in crops:
            hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, (0, 120, 80), (180, 255, 255))
            h = cv2.calcHist([hsv], [0], mask, [36], [0, 180]).ravel().astype(np.float32)
            feats.append(h + 1e-3)
        return l2_normalize(np.stack(feats)) if feats else np.zeros((0, 36), np.float32)


@dataclass
class Obj:
    color: str
    box: tuple[int, int, int, int]


def draw_block(img: np.ndarray, color: str, box: tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[color], -1)
    # Texture so the crop passes the blur gate.
    shade = tuple(int(v * 0.75) for v in COLORS[color])
    for y in range(y1 + 4, y2, 8):
        cv2.line(img, (x1 + 2, y), (x2 - 2, y), shade, 2)


def render(size: tuple[int, int], objs: list[Obj], persons: list[tuple[int, int, int, int]],
           rng: np.random.Generator) -> np.ndarray:
    w, h = size
    img = np.full((h, w, 3), 128, np.uint8)
    img += rng.integers(0, 6, img.shape, dtype=np.uint8)
    for o in objs:
        draw_block(img, o.color, o.box)
    for p in persons:
        cv2.rectangle(img, p[:2], p[2:], (0, 0, 0), -1)
    return img


def reference_image(color: str, size: int = 240) -> np.ndarray:
    img = np.full((size, size, 3), 200, np.uint8)
    draw_block(img, color, (size // 3, size // 5, 2 * size // 3, 4 * size // 5))
    return img


def make_video(path: Path, scenario, duration: float, fps: float = 10.0,
               size: tuple[int, int] = (640, 400)) -> Path:
    """scenario(t) -> (objs, person_boxes)."""
    rng = np.random.default_rng(0)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(int(duration * fps)):
        objs, persons = scenario(i / fps)
        vw.write(render(size, objs, persons, rng))
    vw.release()
    return path
