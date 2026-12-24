"""Domain types shared by the vision pipeline, event engine and API."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


class Lifecycle(str, Enum):
    NOT_SEEN = "NOT_SEEN"
    CANDIDATE = "CANDIDATE"
    PRESENT = "PRESENT"
    MOVING = "MOVING"
    PENDING_VERIFICATION = "PENDING_VERIFICATION"
    POSSIBLE_REMOVAL = "POSSIBLE_REMOVAL"
    RETURNED = "RETURNED"
    UNRESOLVED = "UNRESOLVED"


class Visibility(str, Enum):
    CLEAR = "clear"
    POSSIBLY_OCCLUDED = "possibly_occluded"
    LOW_QUALITY = "low_quality"
    CAMERA_UNAVAILABLE = "camera_unavailable"


class EventType(str, Enum):
    POSSIBLE_REMOVAL = "POSSIBLE_REMOVAL"
    MOVED_WITHIN_AREA = "MOVED_WITHIN_AREA"
    VISIBILITY_LOST = "VISIBILITY_LOST"  # Unresolved: lost without departure evidence
    NEEDS_REVIEW = "NEEDS_REVIEW"  # Hidden for a long time


class MatchStatus(str, Enum):
    ACCEPTED = "accepted"
    AMBIGUOUS = "ambiguous"
    UNKNOWN = "unknown"
    LOW_QUALITY = "low_quality"


@dataclass
class Detection:
    box: Box
    conf: float
    category: str
    # For people: their outline (N x 2 polygon, frame pixels) from the segmentation model.
    outline: np.ndarray | None = field(default=None, repr=False, compare=False)


@dataclass
class MatchResult:
    status: MatchStatus
    product_id: str | None
    score: float
    runner_up_id: str | None = None
    runner_up_score: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)
    # The closest product, accepted or not; and whether it was turned down only because the
    # detector's label doesn't fit that product.
    candidate_id: str | None = None
    wrong_label: bool = False

    @property
    def margin(self) -> float:
        return self.score - self.runner_up_score


@dataclass
class TrackObs:
    """One product track measured in the current frame."""

    tracker_id: int
    box: Box
    conf: float
    category: str
    quality_ok: bool
    quality_reasons: list[str] = field(default_factory=list)
    match: MatchResult | None = None  # set only when recognized this frame


@dataclass
class PersonObs:
    tracker_id: int
    box: Box
    outline: np.ndarray | None = field(default=None, repr=False, compare=False)  # see Detection


@dataclass
class InstanceObs:
    """Registry view of a session instance at time t, consumed by the event engine."""

    instance_id: str
    product_id: str
    measured: bool  # True only if an actual detection supports it this frame
    box: Box  # measured box, or Last Seen box when not measured
    last_observed_at: float
    uncertainty_px: float
    tracker_id: int | None
    quality_ok: bool = True
    reattached: str | None = None  # "short_gap" | "reacquired" when reconnected this frame


def instance_label(name: str, instance_id: str, copies: int) -> str:
    """'Water bottle #2' for a product with several copies in view; the name alone otherwise."""
    n = instance_id.rsplit("-inst-", 1)[-1].lstrip("0")
    return f"{name} #{n}" if copies > 1 and n.isdigit() else name


def box_center(b: Box) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def box_area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def overlap_fraction(b: Box, other: Box) -> float:
    """Fraction of b's area covered by other."""
    ix = max(0.0, min(b[2], other[2]) - max(b[0], other[0]))
    iy = max(0.0, min(b[3], other[3]) - max(b[1], other[1]))
    a = box_area(b)
    return (ix * iy) / a if a > 0 else 0.0


def box_iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def box_diag(b: Box) -> float:
    return ((b[2] - b[0]) ** 2 + (b[3] - b[1]) ** 2) ** 0.5
