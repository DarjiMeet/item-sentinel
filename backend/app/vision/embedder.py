"""Appearance embedding adapters.

Reference photos and camera crops go through exactly the same preprocessing:
letterbox to a square (so tall objects like bottles are not center-cropped away),
resize, ImageNet normalization, frozen DINOv2 CLS feature, L2 normalization.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class Embedder(Protocol):
    version: str  # changes whenever cached reference embeddings must be rebuilt

    def embed(self, crops: list[np.ndarray]) -> np.ndarray: ...


def letterbox_square(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    fill = img.reshape(-1, img.shape[2]).mean(axis=0) if img.size else 0
    canvas = np.empty((s, s, img.shape[2]), dtype=img.dtype)
    canvas[:] = fill
    y, x = (s - h) // 2, (s - w) // 2
    canvas[y:y + h, x:x + w] = img
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class Dinov2Embedder:
    def __init__(self, model_dir: str | Path, input_size: int = 224, batch_size: int = 8,
                 torch_threads: int = 3, device: str = "cpu"):
        import torch
        from transformers import AutoModel

        torch.set_num_threads(torch_threads)
        self._torch = torch
        self.device = device
        model_dir = Path(model_dir)
        # Kept in fp32 on every device so embeddings (and calibrated thresholds)
        # stay comparable between CPU and GPU machines.
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True).eval().to(device)
        manifest = model_dir / "MANIFEST.json"
        rev = json.loads(manifest.read_text()).get("revision", "unknown") if manifest.exists() else "unknown"
        self.input_size = input_size
        self.batch_size = batch_size
        self.version = f"dinov2-small@{rev[:12]}/cls/lb{input_size}"

    def _prep(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(letterbox_square(bgr, self.input_size), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return x.transpose(2, 0, 1)

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, 384), dtype=np.float32)
        out = []
        for i in range(0, len(crops), self.batch_size):
            batch = np.stack([self._prep(c) for c in crops[i:i + self.batch_size]])
            with self._torch.inference_mode():
                x = self._torch.from_numpy(batch).to(self.device)
                feats = self.model(pixel_values=x).pooler_output
            out.append(feats.cpu().numpy())
        return l2_normalize(np.concatenate(out).astype(np.float32))
