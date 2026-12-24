import numpy as np

from app.config import HealthCfg
from app.vision.capture import Health, SceneMonitor


def test_frozen_feed_is_flagged_and_live_feed_is_not():
    cfg = HealthCfg(frozen_s=1.0)
    rng = np.random.default_rng(0)
    still = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    frozen, live = Health(), Health()
    a, b = SceneMonitor(cfg, detect_frozen=True), SceneMonitor(cfg, detect_frozen=True)
    for k in range(60):  # 2 s at 30 fps; checked ~10x per second
        t = k / 30
        a.update(t, still, frozen)
        b.update(t, rng.integers(0, 255, (240, 320, 3), dtype=np.uint8), live)
    assert frozen.frozen and not live.frozen


def test_zoom_crops_full_views_and_passes_through_already_zoomed_frames():
    import pytest
    from app.vision.capture import Zoom

    z = Zoom.parse({"box": [301, 41, 519.6, 240], "frame": [640, 400]})
    assert z.box == (300, 40, 520, 240) and z.size == (220, 200)  # even-aligned
    view = np.arange(400 * 640 * 3, dtype=np.uint32).reshape(400, 640, 3).astype(np.uint8)
    out, cropped = z.apply(view)
    assert cropped and out.shape == (200, 220, 3) and (out == view[40:240, 300:520]).all()
    same, cropped = z.apply(out)  # the browser already cropped it
    assert not cropped and same is out
    big, cropped = z.apply(np.zeros((800, 1280, 3), np.uint8))  # the view at twice the resolution
    assert cropped and big.shape == (200, 220, 3)
    assert z.to_zoomed([(320.0, 60.0)]) == [(20.0, 20.0)]
    with pytest.raises(ValueError):
        Zoom.parse({"box": [10, 10, 20, 20], "frame": [640, 400]})
