"""Fetch model weights once into models/ and record exact versions + SHA-256.

The application never downloads at startup; it loads only these local files.
Re-running is a no-op unless --force is given.

    python scripts/download_models.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import ROOT  # noqa: E402

ASSETS = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
# Open-vocabulary detector and the text encoder it builds prompts with.
WEIGHTS = {
    "yoloe-26m-seg.pt": (f"{ASSETS}/yoloe-26m-seg.pt", "AGPL-3.0 (Ultralytics)"),
    "mobileclip2_b.ts": (f"{ASSETS}/mobileclip2_b.ts", "Apple MobileCLIP2 (see github.com/apple/ml-mobileclip)"),
}
DINO_REPO = "facebook/dinov2-small"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dino-revision", default=None, help="pin a specific HF commit (default: resolve main once)")
    args = ap.parse_args()
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    manifest_path = models / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    for name, (url, license_) in WEIGHTS.items():
        path = models / name
        if args.force or not path.exists():
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, path)
        manifest[name] = {"source": url, "sha256": sha256(path), "license": license_}

    dino_dir = models / "dinov2-small"
    if args.force or not (dino_dir / "config.json").exists():
        from huggingface_hub import HfApi, snapshot_download

        rev = args.dino_revision or HfApi().model_info(DINO_REPO, revision="main").sha
        print(f"downloading {DINO_REPO}@{rev}")
        snapshot_download(DINO_REPO, revision=rev, local_dir=dino_dir,
                          allow_patterns=["config.json", "preprocessor_config.json", "*.safetensors"])
        (dino_dir / "MANIFEST.json").write_text(json.dumps({"repo": DINO_REPO, "revision": rev}, indent=2))
    dino_meta = json.loads((dino_dir / "MANIFEST.json").read_text())
    manifest["dinov2-small"] = {**dino_meta, "license": "Apache-2.0 (DINOv2 weights)",
                                "sha256": {p.name: sha256(p) for p in sorted(dino_dir.glob("*.safetensors"))}}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
