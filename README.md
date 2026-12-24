# ItemSentinel

**Camera-based monitoring that learns your items from a few photos and alerts you when one is removed, with evidence to back up every alert.**

ItemSentinel watches items on a table through a camera. It recognises each registered item, tracks it through blur and occlusion, and raises an alert with a video clip when an item leaves the monitored area. It reports what it observed: movement, possible removal, temporary obstruction or uncertainty. It never judges intent and never identifies people.

> Formerly **TraceGuard**.

<!-- Add a demo GIF or screenshot here, e.g. docs/demo.gif -->
<!-- ![ItemSentinel demo](docs/demo.gif) -->

---

## Key idea: missing is not the same as stolen

A simple "item missing for 5 seconds → alert" rule fires every time someone stands in front of the table. ItemSentinel treats a missing item as a hypothesis and checks the evidence first:

- **Spot checks:** before calling a resting item gone, it compares the item's resting spot with how the item looked there. If the spot still looks the same, the detector simply missed it and no alert is raised.
- **Occlusion awareness:** if a person covers the item, it waits, then verifies the spot is really empty before reporting a possible removal.
- **No forced names:** unregistered objects are shown as *unknown*, never given a catalog name.

## Features

- **Learns items from photos:** add a product with a name, a plain description such as "water bottle" and a few photos. Each photo is auto-cropped with the detector.
- **Teach from the camera:** pick an unidentified object in the live view and turn that camera view into a reference instantly. No photos needed.
- **Open-vocabulary detection:** YOLOE-26 finds objects from text descriptions, so any kind of item works, not only a fixed set of classes.
- **Appearance matching:** DINOv2 embeddings tell your bottle apart from a different one, with unknown-object rejection using a similarity threshold, a margin over the next-best match and a category check.
- **Identical copies:** two identical bottles are tracked as *Water bottle #1* and *#2*, each with its own resting place and alerts.
- **Evidence-backed alerts:** sound, desktop notification and an H.264 clip that starts 2 s before the item was last seen in place, plus a timeline and the reasons behind the alert.
- **Review loop:** mark each alert *Reviewed* or *False alert*.
- **Camera movement detection:** judged from background features only, so people walking past or lighting changes never count as a camera move.
- **Flexible sources:** browser webcam (streamed to the backend over WebSocket), recorded video or an RTSP camera.
- **Table region:** mark the table area; the session zooms into it so small items get more pixels and everything outside is ignored.

## What it reports

| Situation | Outcome |
| --- | --- |
| Registered item stays still | Present, no alert |
| Unregistered object appears | Shown as *unknown &lt;category&gt;* |
| Person passes in front | Hidden, verifying; cancelled when the item is seen again |
| Item picked up and quickly put back | Pending incident cancelled |
| Item moved and settled elsewhere inside the area | **Moved within area** (informational) |
| Item measured leaving the area | **Possible removal** |
| Item covered, then its spot verified empty | **Possible removal** |
| Item vanishes with nobody near it | **Unresolved / visibility lost**, never removal |
| Item hidden for a long time (30 s default) | **Needs review** |
| Item seen again after an alert | **Returned**, added to the same event |
| Camera moved or frozen | Alerts paused until the view is stable again |

## How it works

```
Camera (webcam / video / RTSP)
        │
        ▼
YOLOE-26 open-vocabulary detection ──▶ ByteTrack (separate person and item trackers)
        │                                         │
        ▼                                         ▼
DINOv2 embeddings ──▶ matcher (threshold + margin + category) ──▶ instance registry
                                                                    │
                                                                    ▼
                         timestamp-driven event engine + spot checks + camera-move check
                                                                    │
                                                                    ▼
                         rolling evidence buffer ──▶ H.264 clip ──▶ alert + SQLite ──▶ React dashboard
```

- Catalog products, physical item instances and tracker IDs are kept separate. An identity is confirmed only after several consistent matches.
- Low-quality crops (small, blurry, clipped or covered by a person) never vote on identity.
- All timers run on timestamps, not frame counts, so behaviour doesn't depend on frame rate.
- Recognition runs on new tracks about 4 times per second until confirmed, then about once a second.

## Tech stack

| Layer | Technologies |
| --- | --- |
| Computer vision | YOLOE-26 (open-vocabulary detection + segmentation), MobileCLIP2 text encoder, DINOv2-S, ByteTrack, OpenCV |
| Backend | Python 3.10, FastAPI, WebSockets, PyTorch, SQLite |
| Frontend | React, TypeScript, Vite |
| Testing | pytest (unit + end-to-end on synthetic video) |

## Measured performance

| Setup | Result |
| --- | --- |
| RTX 2070, YOLOE-26m at 640 px | ~23–25 ms per frame |
| RTX 2070, DINOv2-S | ~13 ms per crop; 4 crops batched ~21 ms |
| i5-7400 + RTX 2070, browser webcam at 720p 30 FPS | 30 FPS streamed, **~28–29 FPS processed** |
| Same machine, 1080p | ~21 FPS processed |
| Spot-check similarity on the test scene | Same item 0.85–0.99; emptied spot 0.23–0.59 |

Recognition accuracy on real footage has **not** been measured yet, and thresholds are not yet calibrated. See [Evaluate and tune](#evaluate-and-tune).

## Getting started

### Requirements

- Python 3.10–3.12 (64-bit)
- Node.js 18+
- Recommended: an NVIDIA GPU with driver 525+ (YOLOE-26m is slow on CPU)

### Linux: one-command setup

```bash
./setup.sh            # installs the CUDA build if nvidia-smi finds a GPU, otherwise CPU
```

### Manual setup

```bash
python3 -m venv venv
# CPU
venv/bin/pip install -r backend/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
# or NVIDIA GPU
venv/bin/pip install -r backend/requirements-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu124

cd backend
../venv/bin/python scripts/download_models.py   # YOLOE-26m, MobileCLIP2 text encoder, DINOv2-S (pinned, ~420 MB)
../venv/bin/python scripts/selfcheck.py         # prints the device used and measured latency

cd ../frontend && npm install && npm run build
```

### Windows (PowerShell)

```powershell
py -3.10 -m venv venv
.\venv\Scripts\python.exe -m pip install -r backend\requirements-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu124
cd backend
..\venv\Scripts\python.exe scripts\download_models.py
..\venv\Scripts\python.exe scripts\selfcheck.py      # should print resolved='cuda:0'
cd ..\frontend; npm install; npm run build
```

### Run

```bash
cd backend
../venv/bin/uvicorn app.main:create_app --factory --port 8000 --timeout-graceful-shutdown 3 --ws-per-message-deflate false
```

Open **http://localhost:8000**, then:

1. **Products:** add each item with a name, a plain description and 5–10 photos.
2. **Monitor:** choose a webcam, a recorded video or an RTSP URL, and optionally mark the table region.
3. **Start monitoring.** After a short warm-up, visible items are discovered and monitoring begins automatically.
4. Click an alert to see its reasons, timeline, clip and nearby-person context, then mark it reviewed or false.

Thresholds live in `backend/config.example.yaml`; copy it to `backend/config.yaml` to tune them.

## Evaluate and tune

```bash
cd backend
# Detection and recognition on your own footage (never on the reference photos)
../venv/bin/python scripts/eval_phase1.py --refs refs/ --manifest eval.yaml --out eval_out/

# Deterministic replay and scenario suite (PASS/FAIL per clip)
../venv/bin/python scripts/replay.py data/videos/pickup.mp4 --arm-at 5 --out replay.jsonl
../venv/bin/python scripts/replay.py --scenarios scenarios.yaml
```

Suggested targets: at least 9 of 10 staged clear-view removals flagged, zero alerts across 10 brief-occlusion and 10 quick-return trials, and no forced names across 10 unknown-object trials.

## Tests

```bash
cd backend && ../venv/bin/python -m pytest -q
```

The tests cover the matcher, the identity registry, every row of the outcome table, the evidence buffer and clips, and a full pipeline and API session on synthetic video. They use a fake detector and encoder, so they validate logic, not recognition quality.

## Limitations

- Open-vocabulary detection is only as good as the description; unusual items or vague words may be missed.
- DINOv2 cannot tell identical copies apart, so copies are separated by position. Two identical items swapped while hidden may be reported as moved.
- An item more than 35% covered by a person is not recognised while covered.
- Occlusion is inferred from person and object overlap, not true visibility.
- Nearby people are anonymous tracker IDs; there is no face recognition and no pickup attribution.
- RTSP capture is implemented but untested.

## Licences

Model weights carry their own licences: Ultralytics YOLO/YOLOE is AGPL-3.0, DINOv2 weights are Apache-2.0 and the MobileCLIP2 text encoder is under Apple's licence. See `models/MANIFEST.json` for sources and checksums.

## Author

**Meet Darji** · [GitHub](https://github.com/DarjiMeet) · [LinkedIn](https://www.linkedin.com/in/meet-darji-6a41252a7/)
