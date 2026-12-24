"""Deterministic headless replay of recorded clips through the full pipeline.

Every frame is read in order (no wall-clock pacing, no frame dropping); inference
runs on every frame, or at inference_max_fps by *stream* timestamp when that is
set, so the same clip + config gives the same output. Uses the products enrolled in the app database.

Single clip, writes JSONL (measured detections vs Last Seen boxes, transitions, events):
    python scripts/replay.py data/videos/pickup.mp4 --arm-at 5 --out replay.jsonl

Scenario suite (validation table), prints pass/fail per clip:
    python scripts/replay.py --scenarios scenarios.yaml

scenarios.yaml:
    - clip: data/videos/still.mp4
      expected: []                       # no events at all
    - clip: data/videos/carry_away.mp4
      arm_at: 5                          # optional, default = warm-up time
      polygon: [[80,200],[1200,200],[1200,700],[80,700]]   # optional
      expected:
        - {product: "Red bottle", type: POSSIBLE_REMOVAL}   # product name or id
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import load_settings  # noqa: E402
from app.db import Database  # noqa: E402
from app.session import Catalog, ModelHub  # noqa: E402
from app.vision.capture import FrameSource  # noqa: E402
from app.worker import Pipeline  # noqa: E402


def replay(clip: str, settings, hub, bank, arm_at: float | None, polygon, out_path: Path | None) -> list[dict]:
    src = FrameSource(clip)
    if not src.is_file or not src.open():
        raise SystemExit(f"cannot open recorded clip {clip}")
    arm_at = settings.events.warmup_s if arm_at is None else arm_at
    pipe, events, last_t, armed = None, [], -1e9, False
    out = open(out_path, "w") if out_path else None
    try:
        while True:
            ok, frame, t = src.read()
            if not ok:
                break
            cap = settings.inference_max_fps
            if cap > 0 and t - last_t < 1.0 / cap - 1e-3:
                continue
            last_t = t
            if pipe is None:
                pipe = Pipeline("replay", settings, hub.detector, hub.embedder, bank,
                                (frame.shape[1], frame.shape[0]), polygon, min(cap, src.fps) if cap > 0 else src.fps)
            outputs = []
            if not armed and t >= arm_at:
                outputs += pipe.engine.arm(t)
                armed = True
            r = pipe.process(frame, t)
            outputs += r.outputs
            for o in outputs:
                if o.kind == "event_opened":
                    events.append(o.data)
                elif o.kind == "event_updated":
                    ev = next((e for e in events if e["id"] == o.data["id"]), None)
                    if ev:
                        ev.update({k: v for k, v in o.data.items() if k in ("type", "status")})
                        ev["timeline"].append(o.data["timeline_entry"])
            if out:
                out.write(json.dumps({
                    "t": round(t, 3), "latency_ms": round(r.latency_ms, 1),
                    "measured_tracks": [{"tracker_id": o.tracker_id, "box": [round(v, 1) for v in o.box],
                                         "category": o.category, "quality_ok": o.quality_ok,
                                         "match": None if o.match is None else {
                                             "status": o.match.status.value, "product_id": o.match.product_id,
                                             "similarity": round(o.match.score, 4),
                                             "runner_up": o.match.runner_up_id,
                                             "runner_up_similarity": round(o.match.runner_up_score, 4)}}
                                        for o in r.tracks],
                    "instances": [{"instance_id": i.instance_id, "product_id": i.product_id,
                                   "kind": "measured" if i.measured else "last_seen",
                                   "box": [round(v, 1) for v in i.box],
                                   "uncertainty_px": round(i.uncertainty_px, 1), "tracker_id": i.tracker_id}
                                  for i in r.instances],
                    "persons": [{"tracker_id": p.tracker_id, "box": [round(v, 1) for v in p.box]} for p in r.persons],
                    "outputs": [{"kind": o.kind, **o.data} for o in outputs],
                }) + "\n")
    finally:
        src.release()
        if out:
            out.close()
    return events


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", nargs="?")
    ap.add_argument("--scenarios")
    ap.add_argument("--arm-at", type=float)
    ap.add_argument("--polygon", help='JSON list of [x,y] points')
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if not args.clip and not args.scenarios:
        ap.error("give a clip or --scenarios")

    settings = load_settings()
    hub = ModelHub(settings)
    db = Database(settings.data_path / "app.db")
    bank, names = Catalog(settings, db, hub).build_bank()
    if not len(bank):
        print("WARNING: no enrolled products with usable reference crops; everything will be unknown")
    by_name = {v.lower(): k for k, v in names.items()}

    if args.clip:
        poly = json.loads(args.polygon) if args.polygon else None
        events = replay(args.clip, settings, hub, bank, args.arm_at, poly, args.out)
        for e in events:
            print(f"{e['t_stream']:7.2f}s  {e['type']:18s} {names.get(e['product_id'], e['product_id'])}"
                  f"  status={e['status']}  reasons={e['reasons']}")
        print(f"{len(events)} event(s)" + (f"; per-frame log in {args.out}" if args.out else ""))
        return

    suite = yaml.safe_load(Path(args.scenarios).read_text())
    passed = 0
    for sc in suite:
        events = replay(sc["clip"], settings, hub, bank, sc.get("arm_at"), sc.get("polygon"), None)
        got = Counter((e["product_id"], e["type"]) for e in events)
        want = Counter((by_name.get(str(x["product"]).lower(), x["product"]), x["type"])
                       for x in sc.get("expected") or [])
        ok = got == want
        passed += ok
        fmt = lambda c: ", ".join(f"{names.get(p, p)}:{t}" for (p, t) in sorted(c.elements())) or "none"
        print(f"[{'PASS' if ok else 'FAIL'}] {sc['clip']}\n    expected: {fmt(want)}\n    got:      {fmt(got)}")
    print(f"\n{passed}/{len(suite)} scenarios passed (small staged trials demonstrate behavior, "
          f"not production reliability)")


if __name__ == "__main__":
    main()
