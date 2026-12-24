"""Load the real models offline and report measured latencies on this machine's inference device.

    python scripts/selfcheck.py [--image some.jpg]
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import load_settings  # noqa: E402
from app.session import ModelHub  # noqa: E402


def timeit(fn, n: int) -> list[float]:
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="optional real image to run detection on")
    ap.add_argument("-n", type=int, default=10)
    args = ap.parse_args()
    s = load_settings()
    hub = ModelHub(s)
    print(f"device: configured={s.device!r} resolved={hub.device!r}")

    t0 = time.perf_counter()
    det = hub.detector
    kind = "open-vocabulary" if hasattr(det, "set_vocabulary") else "closed-set"
    print(f"{kind} detector {Path(s.detector.weights).name} loaded in {time.perf_counter() - t0:.1f}s; "
          f"looks for person + {sorted(det.categories)}")
    t0 = time.perf_counter()
    emb = hub.embedder
    print(f"encoder loaded in {time.perf_counter() - t0:.1f}s; version={emb.version}")

    frame = cv2.imread(args.image) if args.image else None
    if frame is None:
        frame = (np.random.default_rng(0).random((720, 1280, 3)) * 255).astype(np.uint8)
    det.detect(frame)  # warm-up
    d = timeit(lambda: det.detect(frame), args.n)
    crops = [frame[:200, :120]] * 4
    emb.embed(crops[:1])
    e1 = timeit(lambda: emb.embed(crops[:1]), args.n)
    e4 = timeit(lambda: emb.embed(crops), args.n)
    v = emb.embed(crops[:1])
    print(f"embedding dim={v.shape[1]} norm={np.linalg.norm(v[0]):.3f}")
    print(f"detect {frame.shape[1]}x{frame.shape[0]} @imgsz={s.detector.imgsz}: "
          f"median {statistics.median(d):.0f} ms")
    print(f"embed 1 crop: median {statistics.median(e1):.0f} ms; 4 crops batched: median {statistics.median(e4):.0f} ms")
    if args.image:
        for x in det.detect(frame):
            print(f"  {x.category:12s} conf={x.conf:.2f} box={[round(c) for c in x.box]}")
    est = 1000 / (statistics.median(d) + statistics.median(e1))
    cap = f"capped at {s.inference_max_fps:g} FPS" if s.inference_max_fps > 0 else "uncapped: follows the camera"
    print(f"rough upper bound on inference rate with one recognition per frame: {est:.1f} FPS ({cap})")


if __name__ == "__main__":
    main()
