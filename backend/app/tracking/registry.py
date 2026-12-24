"""Session instance registry.

Keeps three identifiers apart:
  product_id  - catalog entry (across sessions)
  instance_id - one observed physical object (this session)
  tracker_id  - association ID from ByteTrack (may change after a tracking failure)

An instance is "measured" only when its attached track has a real detection in
the current frame. When unobserved it keeps its Last Seen box and an uncertainty
radius that grows with elapsed time; nothing is extrapolated.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.config import TrackingCfg
from app.models import Box, InstanceObs, MatchStatus, TrackObs, box_center

INFEASIBLE = 1e6


@dataclass
class Vote:
    t: float
    status: MatchStatus
    product_id: str | None
    score: float
    candidate_id: str | None = None
    wrong_label: bool = False


@dataclass
class TrackState:
    tracker_id: int
    category: str
    first_seen: float
    last_seen: float
    box: Box
    votes: deque = field(default_factory=lambda: deque(maxlen=24))
    last_recognized_at: float = -math.inf
    instance_id: str | None = None
    contradictions: int = 0
    ambiguous: str | None = None  # reason a label is being withheld
    measured: bool = False
    quality_ok: bool = True


@dataclass
class InstanceState:
    instance_id: str
    product_id: str
    created_at: float
    last_observed_at: float
    last_good_match_at: float
    box: Box
    tracker_id: int | None = None
    tracker_history: list[int] = field(default_factory=list)
    path: deque = field(default_factory=lambda: deque(maxlen=90))
    quality_ok: bool = True


class InstanceRegistry:
    def __init__(self, cfg: TrackingCfg, frame_size: tuple[int, int]):
        self.cfg = cfg
        w, h = frame_size
        self.diag = math.hypot(w, h)
        self.tracks: dict[int, TrackState] = {}
        self.instances: dict[str, InstanceState] = {}
        self._counter: dict[str, int] = {}

    # ---- recognition scheduling -------------------------------------------------
    def needs_recognition(self, tracker_id: int, t: float) -> bool:
        ts = self.tracks.get(tracker_id)
        if ts is None:
            return True
        interval = (self.cfg.recognize_interval_confirmed_s if ts.instance_id
                    else self.cfg.recognize_interval_unconfirmed_s)
        return t - ts.last_recognized_at >= interval

    # ---- vote interpretation -----------------------------------------------------
    def _window(self, ts: TrackState, t: float) -> list[Vote]:
        return [v for v in ts.votes if t - v.t <= self.cfg.confirm_window_s
                and v.status != MatchStatus.LOW_QUALITY]

    def confirmed_product(self, ts: TrackState, t: float) -> str | None:
        votes = self._window(ts, t)
        if not votes:
            return None
        counts: dict[str, int] = {}
        for v in votes:
            if v.status == MatchStatus.ACCEPTED:
                counts[v.product_id] = counts.get(v.product_id, 0) + 1
        if not counts:
            return None
        pid, n = max(counts.items(), key=lambda kv: kv[1])
        if len(counts) > 1 or n < self.cfg.confirm_min_votes or n / len(votes) < self.cfg.confirm_min_fraction:
            return None
        return pid

    def supported_product(self, ts: TrackState, t: float) -> str | None:
        """Weaker evidence used only for short-gap reconnection: the latest eligible
        vote is an acceptance and no recent vote accepted a different product."""
        votes = self._window(ts, t)
        if not votes or votes[-1].status != MatchStatus.ACCEPTED:
            return None
        pid = votes[-1].product_id
        if any(v.status == MatchStatus.ACCEPTED and v.product_id != pid for v in votes):
            return None
        return pid

    # ---- main update -------------------------------------------------------------
    def update(self, t: float, observations: list[TrackObs]) -> list[InstanceObs]:
        for ts in self.tracks.values():
            ts.measured = False
        reattached: dict[str, str] = {}

        for ob in observations:
            ts = self.tracks.get(ob.tracker_id)
            if ts is None:
                ts = TrackState(ob.tracker_id, ob.category, t, t, ob.box)
                self.tracks[ob.tracker_id] = ts
            ts.last_seen, ts.box, ts.measured, ts.quality_ok = t, ob.box, True, ob.quality_ok
            if ts.instance_id is None:
                ts.ambiguous = None  # re-evaluated below every frame
            if ob.match is not None:
                ts.last_recognized_at = t
                ts.votes.append(Vote(t, ob.match.status, ob.match.product_id, ob.match.score,
                                     ob.match.candidate_id, ob.match.wrong_label))
                self._apply_vote_to_attached(ts, ob, t)

        # Forget tracks the tracker has certainly abandoned.
        for tid in [k for k, ts in self.tracks.items() if t - ts.last_seen > self.cfg.max_gap_s]:
            ts = self.tracks.pop(tid)
            if ts.instance_id and self.instances[ts.instance_id].tracker_id == tid:
                self.instances[ts.instance_id].tracker_id = None

        self._reconnect(t, reattached)
        self._create_instances(t)

        out = []
        for inst in self.instances.values():
            ts = self.tracks.get(inst.tracker_id) if inst.tracker_id is not None else None
            measured = ts is not None and ts.measured
            if measured:
                inst.box, inst.last_observed_at, inst.quality_ok = ts.box, t, ts.quality_ok
                cx, cy = box_center(ts.box)
                inst.path.append((t, cx, cy))
            out.append(InstanceObs(
                instance_id=inst.instance_id, product_id=inst.product_id, measured=measured,
                box=inst.box, last_observed_at=inst.last_observed_at,
                uncertainty_px=self.uncertainty_px(inst, t),
                tracker_id=inst.tracker_id if measured else None,
                quality_ok=inst.quality_ok, reattached=reattached.get(inst.instance_id)))
        return out

    def uncertainty_px(self, inst: InstanceState, t: float) -> float:
        elapsed = max(0.0, t - inst.last_observed_at)
        return self.diag * (self.cfg.base_uncertainty_frac + self.cfg.max_speed_frac * elapsed)

    def _apply_vote_to_attached(self, ts: TrackState, ob: TrackObs, t: float) -> None:
        if ts.instance_id is None or ob.match.status == MatchStatus.LOW_QUALITY:
            return  # poor crops never overturn a reliable label
        inst = self.instances[ts.instance_id]
        if ob.match.status == MatchStatus.ACCEPTED and ob.match.product_id == inst.product_id:
            ts.contradictions = 0
            inst.last_good_match_at = t
            return
        ts.contradictions += 1
        if ts.contradictions >= self.cfg.contradict_votes:
            # Consistent clear-view disagreement: stop asserting this identity.
            inst.tracker_id = None
            ts.instance_id = None
            ts.contradictions = 0

    def _attach(self, inst: InstanceState, ts: TrackState) -> None:
        if inst.tracker_id is not None and inst.tracker_id in self.tracks:
            self.tracks[inst.tracker_id].instance_id = None
        inst.tracker_id = ts.tracker_id
        if not inst.tracker_history or inst.tracker_history[-1] != ts.tracker_id:
            inst.tracker_history.append(ts.tracker_id)
        ts.instance_id = inst.instance_id
        ts.ambiguous = None
        ts.contradictions = 0

    def _instance_measured(self, inst: InstanceState) -> bool:
        ts = self.tracks.get(inst.tracker_id) if inst.tracker_id is not None else None
        return ts is not None and ts.measured

    def _copies(self, product_id: str) -> int:
        return sum(1 for i in self.instances.values() if i.product_id == product_id)

    def _reconnect(self, t: float, reattached: dict[str, str]) -> None:
        lost = [i for i in self.instances.values() if not self._instance_measured(i)]
        free = [ts for ts in self.tracks.values() if ts.measured and ts.instance_id is None]
        if not lost or not free:
            return
        cost = np.full((len(lost), len(free)), INFEASIBLE)
        kind: dict[tuple[int, int], str] = {}
        for i, inst in enumerate(lost):
            elapsed = t - inst.last_observed_at
            lx, ly = box_center(inst.box)
            # With several copies of this product, only nearby tracks can be this copy.
            reach = self.cfg.copy_reconnect_frac * self.diag if self._copies(inst.product_id) > 1 else math.inf
            for j, ts in enumerate(free):
                cx, cy = box_center(ts.box)
                dist = math.hypot(cx - lx, cy - ly)
                if dist > reach:
                    continue
                if (elapsed <= self.cfg.max_gap_s
                        and self.supported_product(ts, t) == inst.product_id
                        and dist <= self.uncertainty_px(inst, t)):
                    cost[i, j] = dist / self.uncertainty_px(inst, t)  # in [0, 1]
                    kind[(i, j)] = "short_gap"
                elif self.confirmed_product(ts, t) == inst.product_id:
                    # Reacquisition: identity is confirmed; the nearest candidate wins.
                    cost[i, j] = 1.0 + min(1.0, dist / self.diag)
                    kind[(i, j)] = "reacquired"
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            if cost[i, j] >= INFEASIBLE:
                continue
            rivals_t = [c for jj, c in enumerate(cost[i]) if jj != j and c < INFEASIBLE]
            rivals_i = [c for ii, c in enumerate(cost[:, j]) if ii != i and c < INFEASIBLE]
            # Rivals are always the same product. With one item per product, two similar
            # candidates mean something unexpected; with copies, the joint nearest
            # assignment is the best evidence there is.
            if (self.cfg.max_instances_per_product == 1
                    and any(abs(c - cost[i, j]) < self.cfg.ambiguity_frac for c in rivals_t + rivals_i)):
                # Similarly plausible alternatives: keep ambiguity instead of guessing.
                for jj, c in enumerate(cost[i]):
                    if c < INFEASIBLE:
                        free[jj].ambiguous = "competing_reconnection"
                free[j].ambiguous = "competing_reconnection"
                continue
            self._attach(lost[i], free[j])
            reattached[lost[i].instance_id] = kind[(i, j)]

    def _create_instances(self, t: float) -> None:
        for ts in self.tracks.values():
            if not ts.measured or ts.instance_id is not None or ts.ambiguous == "competing_reconnection":
                continue
            pid = self.confirmed_product(ts, t)
            if pid is None:
                continue
            limit = self.cfg.max_instances_per_product
            if limit and self._copies(pid) >= limit:
                ts.ambiguous = "duplicate_identity"
                continue
            n = self._counter.get(pid, 0) + 1
            self._counter[pid] = n
            inst = InstanceState(f"{pid}-inst-{n:02d}", pid, t, t, t, ts.box)
            self.instances[inst.instance_id] = inst
            self._attach(inst, ts)

    # ---- display -----------------------------------------------------------------
    def track_views(self, t: float) -> list[dict]:
        views = []
        for ts in self.tracks.values():
            if not ts.measured:
                continue
            inst = self.instances.get(ts.instance_id) if ts.instance_id else None
            last = ts.votes[-1] if ts.votes else None
            views.append({
                "tracker_id": ts.tracker_id, "box": [round(v, 1) for v in ts.box],
                "category": ts.category,
                "instance_id": inst.instance_id if inst else None,
                "product_id": inst.product_id if inst else None,
                "ambiguous": ts.ambiguous,
                "last_match": None if last is None else {
                    "status": last.status.value, "product_id": last.product_id,
                    "similarity": round(last.score, 3), "candidate_id": last.candidate_id,
                    "wrong_label": last.wrong_label},
            })
        return views
