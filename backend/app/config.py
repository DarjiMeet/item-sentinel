"""Runtime configuration.

Every numeric threshold here is a prototype starting value, not a validated
setting. Calibrate on held-out room footage (scripts/eval_phase1.py,
scripts/replay.py) before trusting any of them.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import AliasChoices, BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]

# Legacy product category from the closed-set detector: matched against any detected
# object on appearance alone. New products describe what they are instead.
OTHER_CATEGORY = "other"


class DetectorCfg(BaseModel):
    # Open-vocabulary YOLOE-26m: finds objects from text, so each product's "what is it"
    # description is something it looks for. A closed-set YOLO checkpoint also works;
    # then only its own classes can be detected.
    weights: str = "models/yoloe-26m-seg.pt"
    # Text encoder YOLOE turns the vocabulary into prompts with (loaded from here, never downloaded).
    text_encoder: str = "models/mobileclip2_b.ts"
    imgsz: int = 640
    # Low on purpose: the tracker decides which detections start or keep tracks.
    conf: float = 0.1
    # With a table region set, detect within it (plus a margin, so people approaching are
    # seen) instead of shrinking the whole frame: far more detail on the objects, same cost.
    focus_on_region: bool = True
    region_margin: float = 0.35
    # Everyday objects always looked for, on top of each product's description, so
    # unregistered items in the area are noticed (shown as unknown, never named).
    base_vocabulary: list[str] = Field(
        default=[
            "bottle", "cup", "wine glass", "laptop", "backpack", "handbag", "suitcase",
            "cell phone", "book", "mouse", "keyboard", "remote", "scissors", "vase",
            "umbrella", "teddy bear", "clock", "sports ball",
        ],
        validation_alias=AliasChoices("base_vocabulary", "product_categories"),  # pre-YOLOE configs
    )
    # Labels that are commonly confused with one another; a product may be matched
    # from any label in its group (on top of word overlap, see matcher.categories_compatible).
    category_groups: list[list[str]] = [
        ["bottle", "cup", "vase", "wine glass"],
        ["backpack", "handbag", "suitcase"],
        ["cell phone", "remote"],
        ["laptop", "book", "keyboard"],
    ]


class EmbedderCfg(BaseModel):
    model_dir: str = "models/dinov2-small"
    input_size: int = 224
    batch_size: int = 8
    torch_threads: int = 3


class QualityCfg(BaseModel):
    # A crop needs enough pixels to recognize: judged by area, so thin objects (a remote,
    # a pen, a phone seen edge-on) still qualify, plus a floor on the thinnest side.
    min_crop_area_px: int = 600
    min_side_px: int = 8
    min_blur_var: float = 25.0
    edge_margin_px: int = 3
    max_person_overlap: float = 0.35


class MatchingCfg(BaseModel):
    top_k: int = 3
    accept_threshold: float = 0.55
    margin: float = 0.05
    # The detector's label must fit the product ("bottle" for a "water bottle", or a label
    # learned by teaching), unless the appearance match is at least this strong: open-
    # vocabulary labels are noisy (a remote lying flat comes out as "book"), while different
    # objects rarely look this alike (a different bottle scored 0.31; views taught from the
    # same camera score 0.9+).
    any_label_threshold: float = 0.8


class TrackingCfg(BaseModel):
    # Tuned to YOLOE's score range: open-vocabulary scores run lower than closed-set YOLO's;
    # a clearly visible bottle on the floor scored 0.27. A new track must also persist across
    # consecutive frames, which filters one-off false boxes. Detections between
    # track_low_thresh and track_high_thresh only keep existing tracks alive (e.g. through
    # partial occlusion).
    track_high_thresh: float = 0.2
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.22
    match_thresh: float = 0.8
    track_buffer_s: float = 2.0
    confirm_window_s: float = 2.0
    confirm_min_votes: int = 3
    confirm_min_fraction: float = 0.6
    recognize_interval_unconfirmed_s: float = 0.25
    recognize_interval_confirmed_s: float = 1.0
    contradict_votes: int = 4
    max_gap_s: float = 4.0
    # Maximum plausible speed, as a fraction of the frame diagonal per second.
    max_speed_frac: float = 0.6
    base_uncertainty_frac: float = 0.03
    ambiguity_frac: float = 0.15
    # Copies: several identical items of one product are separate instances (0 = no limit;
    # 1 = one physical item per product, extra copies are marked duplicates).
    max_instances_per_product: int = 0
    # Identical copies can only be told apart by where they are: when a product has several,
    # a lost one is only picked up again within this fraction of the frame diagonal of where
    # it was last seen. A copy appearing elsewhere is another copy, never the missing one.
    copy_reconnect_frac: float = 0.12


class EventCfg(BaseModel):
    # Start monitoring by itself once warm-up ends, and re-learn the scene by itself after the
    # camera is moved. Off: the operator arms (POST /sessions/{id}/arm).
    auto_arm: bool = True
    warmup_s: float = 5.0
    baseline_stable_s: float = 1.5
    unobserved_grace_s: float = 1.0
    verify_delay_s: float = 3.0
    min_clear_obs: int = 3
    settle_s: float = 2.0
    move_jitter_frac: float = 0.35
    exit_confirm_s: float = 1.0
    needs_review_after_s: float = 30.0
    occlusion_overlap: float = 0.2
    # When the detector loses a resting item, its resting spot is compared with how the item
    # looked there (appearance embeddings, cosine similarity). At or above spot_present_sim
    # it is still there and the detector merely missed it: no alert. At or below
    # spot_vacated_sim the spot is verified empty. Measured on real footage: still there
    # 0.85-0.99 (even with the box off by a sixth), emptied 0.23-0.59.
    spot_present_sim: float = 0.75
    spot_vacated_sim: float = 0.65
    spot_check_interval_s: float = 0.5


class EvidenceCfg(BaseModel):
    # A clip runs from pre_s before the incident began (the item last seen in place, or first
    # moved) until post_s after the alert, however long verification took; at most max_clip_s.
    pre_s: float = 10.0
    post_s: float = 5.0
    max_clip_s: float = 90.0
    # Frames kept for evidence clips per second; 0 = every captured frame.
    # max_buffer_bytes bounds memory either way.
    fps: float = 0.0
    # Clips are stored at most this wide: cheaper per frame, and more history fits the buffer.
    max_width: int = 1280
    jpeg_quality: int = 70
    # Bounds memory; the buffer otherwise holds footage back to the start of any open incident.
    max_buffer_bytes: int = 256 * 1024 * 1024
    clips_budget_bytes: int = 1024 * 1024 * 1024


class HealthCfg(BaseModel):
    stale_frame_s: float = 2.0
    frozen_s: float = 3.0
    # Mean grey-level change between frames below which the feed counts as frozen. A frozen
    # feed repeats the same image (0); a live camera's noise alone keeps it above this.
    frozen_diff: float = 0.05
    # The camera counts as moved when the background shifts by more than this fraction of the
    # frame width (2% = 26 px at 1280) and stays there for shift_s.
    shift_frac: float = 0.02
    shift_s: float = 2.0
    # After a move, monitoring re-learns the scene this long after the view settled (auto_arm).
    rearm_after_s: float = 5.0
    reconnect_backoff_s: float = 2.0


class Settings(BaseModel):
    data_dir: str = "data"
    # 0 = no cap: process every frame the source delivers. When inference is slower
    # than the camera, the newest frame is always taken, so the rate adapts to the
    # hardware. Set a positive cap to leave CPU headroom on slow machines.
    inference_max_fps: float = 0.0
    # 0 = send every processed frame to the dashboard preview.
    preview_max_fps: float = 0.0
    # The dashboard preview is drawn and encoded at most this wide (it is shown smaller anyway).
    preview_max_width: int = 1280
    # "auto" = first usable CUDA GPU, else CPU. Or force "cpu" / "cuda" / "cuda:1".
    device: str = "auto"
    detector: DetectorCfg = Field(default_factory=DetectorCfg)
    embedder: EmbedderCfg = Field(default_factory=EmbedderCfg)
    quality: QualityCfg = Field(default_factory=QualityCfg)
    matching: MatchingCfg = Field(default_factory=MatchingCfg)
    tracking: TrackingCfg = Field(default_factory=TrackingCfg)
    events: EventCfg = Field(default_factory=EventCfg)
    evidence: EvidenceCfg = Field(default_factory=EvidenceCfg)
    health: HealthCfg = Field(default_factory=HealthCfg)

    def path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else ROOT / p

    @property
    def data_path(self) -> Path:
        return self.path(self.data_dir)


def load_settings(path: str | os.PathLike | None = None) -> Settings:
    path = path or os.environ.get("THEFT_CONFIG") or None
    if path is None and (ROOT / "backend" / "config.yaml").exists():
        path = ROOT / "backend" / "config.yaml"
    if path is None:
        return Settings()
    with open(path) as f:
        return Settings.model_validate(yaml.safe_load(f) or {})
