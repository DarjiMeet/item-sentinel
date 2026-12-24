"""Inference device selection shared by the detector and the encoder."""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def resolve_device(requested: str) -> str:
    """Map the configured device to a torch device string.

    "auto" picks the first CUDA GPU when one is actually usable and falls back to
    the CPU otherwise. A GPU too old for the installed PyTorch build reports
    is_available() but fails on the first kernel, so a tiny op is tried first.
    Any explicit value ("cpu", "cuda", "cuda:1") is used as given.
    """
    if requested != "auto":
        return requested
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    try:
        (torch.ones(1, device="cuda:0") + 1).item()
    except Exception as e:  # unsupported architecture, driver mismatch, ...
        log.warning("CUDA GPU present but unusable (%s); falling back to CPU", e)
        return "cpu"
    return "cuda:0"
