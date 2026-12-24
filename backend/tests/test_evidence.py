import threading

import cv2
import numpy as np

from app.config import EvidenceCfg
from app.events.evidence import EvidenceRecorder, write_mp4


def frame(i):
    img = np.random.default_rng(i).integers(0, 255, (120, 161, 3), dtype=np.uint8)  # odd width on purpose
    return img


def test_buffer_is_bounded_by_time_and_bytes(tmp_path):
    rec = EvidenceRecorder(EvidenceCfg(pre_s=2, post_s=1, fps=10, max_buffer_bytes=10**9), tmp_path, lambda *a: None)
    for i in range(100):
        rec.push(i * 0.1, frame(i))
    assert rec.frames[-1][0] - rec.frames[0][0] <= 3.0 + 1e-6
    small = EvidenceRecorder(EvidenceCfg(pre_s=100, post_s=1, fps=10, max_buffer_bytes=200_000), tmp_path,
                             lambda *a: None)
    for i in range(100):
        small.push(i * 0.1, frame(i))
    assert small.bytes <= 200_000 and len(small.frames) < 100
    rec.close(), small.close()


def test_clip_written_after_post_event_footage(tmp_path):
    done = threading.Event()
    result = {}

    def on_done(eid, status, clip, thumb, moment_s):
        result.update(eid=eid, status=status, clip=clip, thumb=thumb)
        done.set()

    rec = EvidenceRecorder(EvidenceCfg(pre_s=2, post_s=1, fps=10), tmp_path, on_done)
    for i in range(30):
        rec.push(i * 0.1, frame(i))
    rec.request("s:i:1", 2.5)
    assert not done.is_set()  # waiting for post-event footage
    for i in range(30, 40):
        rec.push(i * 0.1, frame(i))
    assert done.wait(30)
    assert result["status"] == "ready" and result["clip"].exists() and result["thumb"].exists()
    cap = cv2.VideoCapture(str(result["clip"]))
    n = 0
    while cap.read()[0]:
        n += 1
    assert n >= 20
    rec.close()


def test_flush_keeps_pre_event_evidence_on_camera_failure(tmp_path):
    statuses = []
    rec = EvidenceRecorder(EvidenceCfg(pre_s=2, post_s=5, fps=10), tmp_path, lambda e, s, c, t, m: statuses.append(s))
    for i in range(20):
        rec.push(i * 0.1, frame(i))
    rec.request("s:i:2", 1.9)
    rec.flush_all("camera_failure")
    rec.close()
    assert statuses == ["ready"]


def test_received_jpeg_is_stored_as_is_and_clips_are_scaled_when_written(tmp_path):
    rec = EvidenceRecorder(EvidenceCfg(fps=0, max_width=200, pre_s=1, post_s=0.5), tmp_path, lambda *a: None)
    wide = np.zeros((100, 400, 3), np.uint8)
    jpeg = cv2.imencode(".jpg", wide)[1].tobytes()
    rec.push_jpeg(0.0, jpeg)
    assert rec.frames[-1][1] is jpeg  # no decode, no second encode on the way in
    path = tmp_path / "c.mp4"
    write_mp4(path, [(0.0, jpeg), (0.1, jpeg)], max_width=200)
    cap = cv2.VideoCapture(str(path))
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 200
    rec.close()


def test_clip_plays_in_real_time_despite_uneven_frames(tmp_path):
    """Frames at 10 fps with a 1 s stall in the middle: the clip lasts as long as it really
    did (the stall shows as a held frame), instead of skipping through it."""
    ts = [i * 0.1 for i in range(20)] + [3.0 + i * 0.1 for i in range(20)]
    frames = [(t, cv2.imencode(".jpg", frame(i))[1].tobytes()) for i, t in enumerate(ts)]
    path = tmp_path / "u.mp4"
    fps = write_mp4(path, frames)
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert fps == 10 and abs(n / fps - 4.9) < 0.15  # 4.9 s of stream time


def test_clip_starts_before_the_incident_even_when_the_alert_comes_much_later(tmp_path):
    """An item is last seen in place at t=12; it is only declared gone at t=25 (say a person
    stood over it until 22). The clip must show t=12, not just the seconds before the alert."""
    done, result = threading.Event(), {}

    def on_done(eid, status, clip, thumb, moment_s):
        result.update(status=status, clip=clip, moment_s=moment_s)
        done.set()

    rec = EvidenceRecorder(EvidenceCfg(pre_s=2, post_s=1, fps=0), tmp_path, on_done)
    for i in range(260):  # 26 s at 10 fps
        t = i * 0.1
        rec.hold_from = 12.0 - 2.0 if t >= 12.0 else None  # the worker holds footage while the incident is open
        if abs(t - 25.0) < 1e-6:
            rec.request("s:i:3", 25.0, 12.0)
            rec.hold_from = None  # decided: the clip request keeps what it needs
        rec.push(t, frame(i))
    rec.push(26.1, frame(261))
    assert done.wait(30) and result["status"] == "ready"
    cap = cv2.VideoCapture(str(result["clip"]))
    n = 0
    while cap.read()[0]:
        n += 1
    assert n >= 150  # 10 s .. 26 s at 10 fps
    assert 1.8 <= result["moment_s"] <= 2.2  # the incident is 2 s into the clip
    rec.close()


def test_buffer_never_holds_more_than_max_clip(tmp_path):
    rec = EvidenceRecorder(EvidenceCfg(pre_s=2, post_s=1, fps=10, max_clip_s=5), tmp_path, lambda *a: None)
    rec.hold_from = 0.0
    for i in range(200):
        rec.push(i * 0.1, frame(i))
    assert rec.frames[-1][0] - rec.frames[0][0] <= 5.0 + 1e-6
    rec.close()
