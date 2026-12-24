"""Phase 1 gate: offline detection + recognition evaluation on held-out room clips.

Never evaluate on the reference photos themselves.

    python scripts/eval_phase1.py --refs refs/ --manifest eval.yaml --out eval_out/

refs/ layout (one folder per product, inside its detector category):
    refs/bottle/red_bottle/*.jpg
    refs/laptop/office_laptop/*.jpg

eval.yaml:
    sample_fps: 2
    clips:
      - path: clips/table_a.mp4
        present: [red_bottle, office_laptop]   # products visible in this clip
      - path: clips/other_bottles.mp4
        present: []                            # unknown objects only: any acceptance is a false accept

Without per-frame box annotations, the metrics are frame-level proxies:
  * candidate rate   - frames where the product is present and the detector proposed
                       at least one candidate of a compatible category
  * match coverage   - frames where the product is present and some candidate was accepted as it
  * false accepts    - acceptances of a product that is not present in the clip, plus
                       duplicate acceptances of one product in a frame
  * similarity distributions: per frame, the best similarity to each product,
                       split into present (own) / absent (impostor) / unknown-only clips
Crops for failures are exported for inspection.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import load_settings  # noqa: E402
from app.matching.matcher import ReferenceBank  # noqa: E402
from app.models import MatchStatus  # noqa: E402
from app.session import ModelHub  # noqa: E402
from app.vision.detector import PERSON  # noqa: E402
from app.vision.enroll import extract_reference  # noqa: E402
from app.vision.quality import assess, crop  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def enroll(refs_dir: Path, hub: ModelHub, out: Path) -> tuple[dict, dict]:
    refs, cats = {}, {}
    report = []
    for cat_dir in sorted(p for p in refs_dir.iterdir() if p.is_dir()):
        for prod_dir in sorted(p for p in cat_dir.iterdir() if p.is_dir()):
            crops = []
            for img_path in sorted(p for p in prod_dir.iterdir() if p.suffix.lower() in IMG_EXT):
                img = cv2.imread(str(img_path))
                ex = extract_reference(img, hub.detector, hub.compatible_categories(cat_dir.name)) \
                    if img is not None else None
                if ex is None or ex.status != "ok":
                    report.append({"image": str(img_path), "status": "needs_crop",
                                   "reason": ex.reason if ex else "unreadable"})
                    continue
                c = crop(img, ex.box, pad=0.06)
                crops.append(c)
                (out / "ref_crops" / prod_dir.name).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / "ref_crops" / prod_dir.name / img_path.name), c)
            if crops:
                refs[prod_dir.name] = hub.embedder.embed(crops)
                cats[prod_dir.name] = cat_dir.name
            report.append({"product": prod_dir.name, "category": cat_dir.name, "usable_refs": len(crops)})
    (out / "enrollment.json").write_text(json.dumps(report, indent=2))
    return refs, cats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("eval_out"))
    args = ap.parse_args()
    s = load_settings()
    hub = ModelHub(s)
    args.out.mkdir(parents=True, exist_ok=True)
    fail_dir = args.out / "failures"
    fail_dir.mkdir(exist_ok=True)

    refs, cats = enroll(args.refs, hub, args.out)
    if not refs:
        raise SystemExit("no usable reference crops; see enrollment.json")
    bank = ReferenceBank(refs, cats, s.detector.category_groups, s.matching)
    products = bank.product_ids
    man = yaml.safe_load(args.manifest.read_text())
    sample_fps = float(man.get("sample_fps", 2))

    stats = {p: defaultdict(int) for p in products}
    dist = {"own": [], "impostor": [], "unknown_clip": []}
    rows = []
    false_accepts = 0
    total_accepts = 0
    for clip in man["clips"]:
        present = set(clip.get("present") or [])
        unknown_clip = not present
        cap = cv2.VideoCapture(clip["path"])
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, round(fps / sample_fps))
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if (idx - 1) % step:
                continue
            t = (idx - 1) / fps
            dets = hub.detector.detect(frame)
            persons = [d.box for d in dets if d.category == PERSON]
            cands = [d for d in dets if d.category != PERSON]
            best = {p: (-1.0, None) for p in products}
            accepted = defaultdict(list)
            evaluated = []
            for d in cands:
                q = assess(frame, d.box, persons, s.quality)
                if not q.ok:
                    continue
                c = crop(frame, d.box)
                e = hub.embedder.embed([c])[0]
                m = bank.match(e, d.category)
                evaluated.append((d, c, m))
                for p, sc in m.scores.items():
                    if bank.compatible(p, d.category) and sc > best[p][0]:
                        best[p] = (sc, c)
                if m.status == MatchStatus.ACCEPTED:
                    accepted[m.product_id].append(c)
            for p in products:
                sc, c = best[p]
                has_cand = any(bank.compatible(p, d.category) for d in cands)
                if p in present:
                    stats[p]["frames_present"] += 1
                    stats[p]["candidate_frames"] += has_cand
                    stats[p]["matched_frames"] += bool(accepted.get(p))
                    if sc >= 0:
                        dist["own"].append(sc)
                    if not accepted.get(p) and c is not None:
                        cv2.imwrite(str(fail_dir / f"missed_{p}_{Path(clip['path']).stem}_{t:07.2f}.jpg"), c)
                elif sc >= 0:
                    dist["unknown_clip" if unknown_clip else "impostor"].append(sc)
                n_acc = len(accepted.get(p, []))
                total_accepts += n_acc
                wrong = n_acc if p not in present else max(0, n_acc - 1)
                if wrong:
                    false_accepts += wrong
                    stats[p]["false_accepts"] += wrong
                    for k, c2 in enumerate(accepted[p][-wrong:]):
                        cv2.imwrite(str(fail_dir / f"falseaccept_{p}_{Path(clip['path']).stem}_{t:07.2f}_{k}.jpg"), c2)
                rows.append({"clip": clip["path"], "t": round(t, 2), "product": p, "present": p in present,
                             "best_similarity": round(sc, 4), "accepted": len(accepted.get(p, []))})
        cap.release()

    with open(args.out / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["clip"])
        w.writeheader()
        w.writerows(rows)

    summary = {"thresholds": s.matching.model_dump(), "encoder": hub.embedder.version, "per_product": {},
               "accepted_total": total_accepts, "false_accepts": false_accepts,
               "accepted_precision": None if not total_accepts else round(1 - false_accepts / total_accepts, 4)}
    for p in products:
        st = stats[p]
        n = st["frames_present"]
        summary["per_product"][p] = {
            "frames_present": n,
            "candidate_rate": round(st["candidate_frames"] / n, 3) if n else None,
            "match_coverage": round(st["matched_frames"] / n, 3) if n else None,
            "false_accepts": st["false_accepts"]}
    for k, v in dist.items():
        summary[f"similarity_{k}"] = (None if not v else
                                      {q: round(float(np.percentile(v, q)), 4) for q in (5, 25, 50, 75, 95, 100)})
    neg = dist["impostor"] + dist["unknown_clip"]
    if neg and dist["own"]:
        thr = float(max(neg)) + 1e-3
        summary["zero_false_accept_threshold_on_this_data"] = round(thr, 4)
        summary["own_frames_above_that_threshold"] = round(float(np.mean(np.array(dist["own"]) >= thr)), 3)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        for k, v in dist.items():
            if v:
                ax.hist(v, bins=40, range=(0, 1), alpha=0.5, label=f"{k} (n={len(v)})")
        ax.axvline(s.matching.accept_threshold, color="k", ls="--", label="accept threshold")
        ax.set_xlabel("best similarity per frame (not a probability)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out / "similarity_hist.png", dpi=120)
    except ImportError:
        pass
    print(f"\nwrote {args.out}/summary.json, frames.csv, similarity_hist.png, failures/")


if __name__ == "__main__":
    main()
