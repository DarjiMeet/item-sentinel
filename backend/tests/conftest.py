import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import EventCfg, EvidenceCfg, QualityCfg, Settings, TrackingCfg  # noqa: E402


@pytest.fixture
def fast_settings(tmp_path) -> Settings:
    """Compressed timings so scripted scenarios run in a few seconds of stream time."""
    return Settings(
        data_dir=str(tmp_path / "data"),
        inference_max_fps=10.0,
        quality=QualityCfg(min_blur_var=1.0),
        tracking=TrackingCfg(confirm_window_s=1.0, confirm_min_votes=2, recognize_interval_unconfirmed_s=0.05,
                             recognize_interval_confirmed_s=0.3, max_gap_s=2.0),
        events=EventCfg(warmup_s=1.0, baseline_stable_s=0.5, unobserved_grace_s=0.4, verify_delay_s=1.0,
                        min_clear_obs=2, settle_s=1.0, exit_confirm_s=0.5, needs_review_after_s=6.0),
        evidence=EvidenceCfg(pre_s=3.0, post_s=1.0, fps=8.0),
    )
