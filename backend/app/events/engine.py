"""Timestamp-driven event engine. Absence alone is never treated as removal.

Pure logic: consumes registry InstanceObs plus scene context each tick and returns
state changes and event records. It performs no I/O and never reads the clock,
so recorded replays are deterministic and every rule is unit-testable.

Decision rules (see the design brief, section 6):
  * Possible Removal needs departure evidence: either a measured matched
    trajectory that leaves the monitored area, or observed movement away from
    the resting position followed by a clear, stable view of the vacated
    location with no reacquisition.
  * A stationary item that simply stops being detected is first looked for where it rests
    (spot checks: the caller compares that spot with how the item looked there). If it still
    looks the same, the detector merely missed it: no incident. If the spot is verified empty
    and a person was next to it or something covered it first, that is removal evidence;
    otherwise it becomes Unresolved / Visibility Lost, never Possible Removal.
  * While the expected location is obstructed, verification stays pending; long
    obstruction yields Needs Review, not a removal claim.
  * Camera problems suspend all new decisions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.config import EventCfg
from app.models import (Box, EventType, InstanceObs, Lifecycle, PersonObs, Visibility, box_center,
                        box_diag, overlap_fraction)

DECIDED = {EventType.POSSIBLE_REMOVAL, EventType.VISIBILITY_LOST, EventType.NEEDS_REVIEW}
EDGE_INSET = 0.03


@dataclass
class Output:
    kind: str  # "state" | "event_opened" | "event_updated"
    data: dict


@dataclass
class Incident:
    seq: int
    opened_at: float
    reason: str
    departure_observed: bool = False
    exited_at: float | None = None
    clear_since: float | None = None
    clear_obs: int = 0
    event_id: str | None = None
    event_type: EventType | None = None
    nearby_person: str | None = None
    covered: bool = False  # something covered its spot during the incident
    vacated_obs: int = 0  # spot checks that found its resting spot empty
    log: list[dict] = field(default_factory=list)


@dataclass
class TrackedItem:
    instance_id: str
    product_id: str
    lifecycle: Lifecycle = Lifecycle.CANDIDATE
    visibility: Visibility = Visibility.CLEAR
    monitored: bool = False
    rest_box: Box | None = None
    anchor_box: Box | None = None
    anchor_since: float = 0.0
    last_measured_t: float = -math.inf
    last_measured_box: Box | None = None
    incident: Incident | None = None
    seq: int = 0
    last_spot_check: float = -math.inf


class EventEngine:
    def __init__(self, session_id: str, cfg: EventCfg, frame_size: tuple[int, int],
                 polygon: list[tuple[float, float]] | None = None):
        self.session_id = session_id
        self.cfg = cfg
        w, h = frame_size
        if polygon and len(polygon) >= 3:
            pts = polygon
        else:
            ix, iy = w * EDGE_INSET, h * EDGE_INSET
            pts = [(ix, iy), (w - ix, iy), (w - ix, h - iy), (ix, h - iy)]
        self.polygon = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
        self.items: dict[str, TrackedItem] = {}
        self.armed = False
        self.armed_at: float | None = None
        self.suspended = False

    # ---- geometry ----------------------------------------------------------------
    def in_area(self, box: Box) -> bool:
        cx, cy = box_center(box)
        return cv2.pointPolygonTest(self.polygon, (float(cx), float(cy)), False) >= 0

    def _displaced(self, a: Box, b: Box) -> bool:
        (ax, ay), (bx, by) = box_center(a), box_center(b)
        tol = max(6.0, self.cfg.move_jitter_frac * box_diag(b))
        return math.hypot(ax - bx, ay - by) > tol

    # ---- arming ------------------------------------------------------------------
    def arm(self, t: float) -> list[Output]:
        """Confirm the baseline: only items present and stable right now are monitored."""
        out: list[Output] = []
        for it in self.items.values():
            if it.incident is not None:
                self._close_incident(it, t, "rearmed", out)
            recent = t - it.last_measured_t <= self.cfg.unobserved_grace_s
            it.monitored = recent and it.lifecycle in (Lifecycle.PRESENT, Lifecycle.RETURNED)
            if it.monitored:
                it.rest_box = it.last_measured_box
                self._set(it, Lifecycle.PRESENT, it.visibility, t, "armed baseline", out)
        self.armed, self.armed_at, self.suspended = True, t, False
        return out

    def disarm(self) -> None:
        self.armed = False

    # ---- spot checks -------------------------------------------------------------
    def spot_check_candidates(self, t: float) -> list[tuple[str, Box]]:
        """Monitored items the detector has lost for a moment, whose resting spot should be
        compared with how they looked there; pass the similarities to step() as `spots`."""
        due = []
        for it in self.items.values():
            if (it.monitored and self.armed and it.rest_box is not None
                    and t - it.last_measured_t >= 0.5 * self.cfg.unobserved_grace_s
                    and t - it.last_spot_check >= self.cfg.spot_check_interval_s):
                it.last_spot_check = t
                due.append((it.instance_id, it.rest_box))
        return due

    def at_rest(self, instance_id: str, box: Box) -> bool:
        """Whether a monitored item measured at `box` is sitting at its resting position."""
        it = self.items.get(instance_id)
        return bool(it and it.monitored and it.rest_box is not None and it.lifecycle == Lifecycle.PRESENT
                    and not self._displaced(box, it.rest_box))

    def earliest_open_incident(self) -> float | None:
        """Start of the oldest incident that may still raise an alert (footage to keep)."""
        starts = [it.incident.opened_at for it in self.items.values()
                  if it.incident is not None and it.incident.event_id is None]
        return min(starts) if starts else None

    # ---- main step ---------------------------------------------------------------
    def step(self, t: float, instances: list[InstanceObs], persons: list[PersonObs],
             other_boxes: list[Box], camera_ok: bool = True,
             spots: dict[str, float] | None = None) -> list[Output]:
        """`spots`: instance_id -> similarity of its resting spot now to how it looked there,
        for items returned by spot_check_candidates()."""
        out: list[Output] = []
        spots = spots or {}
        self.suspended = not camera_ok
        for ob in instances:
            it = self.items.get(ob.instance_id)
            if it is None:
                it = self.items[ob.instance_id] = TrackedItem(ob.instance_id, ob.product_id)
            blockers = [p.box for p in persons] + [b for b in other_boxes
                                                  if not (ob.measured and b == ob.box)]
            if not camera_ok:
                if it.incident:
                    it.incident.clear_since, it.incident.clear_obs = None, 0
                self._set(it, it.lifecycle, Visibility.CAMERA_UNAVAILABLE, t, "camera unavailable", out)
                continue
            if ob.measured:
                self._measured(it, ob, t, persons, out)
            elif it.monitored and self.armed:
                self._unobserved(it, ob, t, persons, blockers, spots.get(it.instance_id), out)
            elif t - it.last_measured_t >= self.cfg.unobserved_grace_s:
                self._set(it, it.lifecycle, Visibility.POSSIBLY_OCCLUDED
                          if self._occluded(it, blockers) else Visibility.CLEAR, t, "not observed", out)
        return out

    # ---- measured branch -----------------------------------------------------------
    def _measured(self, it: TrackedItem, ob: InstanceObs, t: float, persons: list[PersonObs],
                  out: list[Output]) -> None:
        it.last_measured_t, it.last_measured_box = t, ob.box
        vis = Visibility.CLEAR if ob.quality_ok else Visibility.LOW_QUALITY
        if ob.reattached:
            self._note(it, t, f"reconnected ({ob.reattached})")

        # Track settling at the current position.
        if it.anchor_box is None or self._displaced(ob.box, it.anchor_box):
            it.anchor_box, it.anchor_since = ob.box, t
        settled = t - it.anchor_since >= self.cfg.settle_s

        if not (it.monitored and self.armed):
            # Discovery, or late baseline after arming: become PRESENT once stable.
            if t - it.anchor_since >= self.cfg.baseline_stable_s and self.in_area(ob.box):
                if self.armed:
                    it.monitored, it.rest_box = True, ob.box
                    self._set(it, Lifecycle.PRESENT, vis, t, "late baseline: appeared after arming, stable", out)
                else:
                    self._set(it, Lifecycle.PRESENT, vis, t, "stable", out)
            elif it.lifecycle == Lifecycle.PRESENT:
                self._set(it, Lifecycle.MOVING, vis, t, "moving before baseline", out)
            elif it.lifecycle != Lifecycle.MOVING:
                self._set(it, Lifecycle.CANDIDATE, vis, t, "confirming baseline", out)
            return

        inc = it.incident
        inside = self.in_area(ob.box)
        self._update_nearby(it, persons)

        if not inside:
            if inc is None:
                inc = self._open_incident(it, t, "left_area")
            inc.departure_observed = True
            if inc.exited_at is None:
                inc.exited_at = t
                self._note(it, t, "measured trajectory crossed the monitored-area boundary")
            if inc.event_type != EventType.POSSIBLE_REMOVAL:
                self._set(it, Lifecycle.MOVING, vis, t, "outside monitored area", out)
                if t - inc.exited_at >= self.cfg.exit_confirm_s:
                    self._decide(it, t, EventType.POSSIBLE_REMOVAL, [
                        "matched object observed leaving the monitored area",
                        f"remained outside for {t - inc.exited_at:.1f}s"], out)
            return

        if inc is not None and inc.exited_at is not None:
            inc.exited_at = None
            self._note(it, t, "re-entered monitored area")

        if inc is not None and inc.event_type in DECIDED:
            # Seen again after an alert: append Returned, never delete history.
            self._note(it, t, "returned / reacquired in monitored area")
            self._event_update(inc, t, "Returned: object observed again in monitored area", out,
                               status="returned")
            self._close_incident(it, t, "returned", out, quiet=True)
            self._set(it, Lifecycle.RETURNED, vis, t, "observed again after alert", out)
            return

        at_rest = it.rest_box is not None and not self._displaced(ob.box, it.rest_box)
        if at_rest:
            if inc is not None:
                self._note(it, t, "back at resting position; pending incident cancelled")
                self._close_incident(it, t, "cancelled", out)
            if it.lifecycle == Lifecycle.RETURNED and not settled:
                self._set(it, Lifecycle.RETURNED, vis, t, "returned, settling", out)
            else:
                self._set(it, Lifecycle.PRESENT, vis, t, "at resting position", out)
            return

        # Displaced but inside the area.
        if it.lifecycle == Lifecycle.RETURNED:
            if settled:
                it.rest_box = ob.box
                self._set(it, Lifecycle.PRESENT, vis, t, "settled after return", out)
            return
        if inc is None:
            inc = self._open_incident(it, t, "moved")
            self._note(it, t, "left resting position (measured movement)")
        inc.departure_observed = True
        if settled:
            self._decide(it, t, EventType.MOVED_WITHIN_AREA, [
                "object confidently observed at a new position inside the monitored area",
                f"stable there for {t - it.anchor_since:.1f}s"], out)
            it.rest_box = ob.box
            self._close_incident(it, t, "moved_within_area", out, quiet=True)
            self._set(it, Lifecycle.PRESENT, vis, t, "new resting position", out)
        else:
            self._set(it, Lifecycle.MOVING, vis, t, "measured movement", out)

    # ---- unobserved branch -------------------------------------------------------
    def _unobserved(self, it: TrackedItem, ob: InstanceObs, t: float, persons: list[PersonObs],
                    blockers: list[Box], spot: float | None, out: list[Output]) -> None:
        occluded = self._occluded(it, blockers)
        if spot is not None and not occluded and spot >= self.cfg.spot_present_sim:
            self._in_place(it, t, spot, out)
            return
        if t - it.last_measured_t < self.cfg.unobserved_grace_s:
            return
        vis = Visibility.POSSIBLY_OCCLUDED if occluded else Visibility.CLEAR
        inc = it.incident
        if inc is None:
            inc = self._open_incident(it, it.last_measured_t, "unobserved")
            displaced = (it.rest_box is not None and it.last_measured_box is not None
                         and self._displaced(it.last_measured_box, it.rest_box))
            inc.departure_observed = displaced
            self._note(it, t, "no longer observed" + (" after leaving rest position" if displaced else ""))
        self._update_nearby(it, persons)
        if spot is not None and not occluded and spot <= self.cfg.spot_vacated_sim:
            inc.vacated_obs += 1
            if inc.vacated_obs == 1:
                self._note(it, t, f"its resting spot no longer shows it (appearance match {spot:.2f})")

        if occluded:
            inc.covered = True
            inc.clear_since, inc.clear_obs = None, 0
        else:
            if inc.clear_since is None:
                inc.clear_since = t
            inc.clear_obs += 1
        clear_ok = (inc.clear_since is not None
                    and t - inc.clear_since >= self.cfg.verify_delay_s
                    and inc.clear_obs >= self.cfg.min_clear_obs
                    and t - inc.opened_at >= self.cfg.verify_delay_s)

        if inc.event_type == EventType.POSSIBLE_REMOVAL:
            self._set(it, Lifecycle.POSSIBLE_REMOVAL, vis, t, "not reacquired", out)
            return
        if inc.exited_at is not None and t - inc.exited_at >= self.cfg.exit_confirm_s:
            self._decide(it, t, EventType.POSSIBLE_REMOVAL, [
                "matched object observed leaving the monitored area",
                "not reacquired in the monitored area"], out)
        elif clear_ok and inc.departure_observed:
            self._decide(it, t, EventType.POSSIBLE_REMOVAL, [
                "movement away from resting position was observed",
                f"vacated location clear for {t - inc.clear_since:.1f}s ({inc.clear_obs} clear observations)",
                "not reacquired in the monitored area"], out)
        elif clear_ok and inc.vacated_obs >= 2 and (inc.nearby_person or inc.covered):
            self._decide(it, t, EventType.POSSIBLE_REMOVAL, [
                "its resting spot no longer shows it (appearance check)",
                "a person was next to it when it disappeared" if inc.nearby_person
                else "something covered it just before it disappeared",
                f"spot clear for {t - inc.clear_since:.1f}s; not reacquired in the monitored area"], out)
        elif clear_ok and inc.event_type is None:
            self._decide(it, t, EventType.VISIBILITY_LOST, [
                "object stopped being detected without observed departure",
                "its resting spot looks empty, but nobody was seen near it" if inc.vacated_obs >= 2
                else "possible detector failure; not treated as removal"], out)
        elif inc.event_type is None and t - inc.opened_at >= self.cfg.needs_review_after_s:
            self._decide(it, t, EventType.NEEDS_REVIEW, [
                f"hidden for {t - inc.opened_at:.0f}s",
                "expected location never clear long enough to verify"], out)

        lc = {EventType.POSSIBLE_REMOVAL: Lifecycle.POSSIBLE_REMOVAL,
              EventType.VISIBILITY_LOST: Lifecycle.UNRESOLVED,
              EventType.NEEDS_REVIEW: Lifecycle.UNRESOLVED}.get(inc.event_type, Lifecycle.PENDING_VERIFICATION)
        self._set(it, lc, vis, t, "awaiting verification" if lc == Lifecycle.PENDING_VERIFICATION
                  else inc.event_type.value, out)

    def _in_place(self, it: TrackedItem, t: float, spot: float, out: list[Output]) -> None:
        """The detector lost it, but its resting spot still shows it: it is there."""
        it.last_measured_t = t
        inc = it.incident
        if inc is not None and inc.event_type in DECIDED:
            self._note(it, t, f"seen in place again (appearance match {spot:.2f})")
            self._event_update(inc, t, "Returned: seen at its resting spot again (appearance check)", out,
                               status="returned")
            self._close_incident(it, t, "returned", out, quiet=True)
            self._set(it, Lifecycle.RETURNED, Visibility.CLEAR, t, "seen in place again", out)
            return
        if inc is not None:
            self._close_incident(it, t, "still in place", out)
        if it.lifecycle != Lifecycle.RETURNED:
            self._set(it, Lifecycle.PRESENT, Visibility.CLEAR, t, "in place (appearance check)", out)

    # ---- helpers -------------------------------------------------------------------
    def _occluded(self, it: TrackedItem, blockers: list[Box]) -> bool:
        spots = [b for b in (it.rest_box, it.last_measured_box) if b is not None]
        return any(overlap_fraction(s, b) >= self.cfg.occlusion_overlap for s in spots for b in blockers)

    def _update_nearby(self, it: TrackedItem, persons: list[PersonObs]) -> None:
        """Anonymous context only; proximity is never treated as proof of pickup."""
        if it.incident is None or it.last_measured_box is None:
            return
        b = it.last_measured_box
        pad_w, pad_h = (b[2] - b[0]) * 0.5, (b[3] - b[1]) * 0.5
        zone = (b[0] - pad_w, b[1] - pad_h, b[2] + pad_w, b[3] + pad_h)
        near = [p for p in persons if overlap_fraction(zone, p.box) > 0.05]
        if len(near) == 1:
            it.incident.nearby_person = f"person-{near[0].tracker_id}"
        elif len(near) > 1:
            it.incident.nearby_person = "ambiguous"

    def _open_incident(self, it: TrackedItem, t: float, reason: str) -> Incident:
        it.seq += 1
        it.incident = Incident(it.seq, t, reason)
        return it.incident

    def _note(self, it: TrackedItem, t: float, what: str) -> None:
        if it.incident is not None:
            it.incident.log.append({"t": round(t, 3), "what": what})

    def _close_incident(self, it: TrackedItem, t: float, resolution: str, out: list[Output],
                        quiet: bool = False) -> None:
        inc = it.incident
        if inc is not None and inc.event_id and not quiet:
            self._event_update(inc, t, f"Incident closed: {resolution}", out, status="closed")
        it.incident = None

    def _decide(self, it: TrackedItem, t: float, etype: EventType, reasons: list[str],
                out: list[Output]) -> None:
        """One event per incident: create it, or upgrade the existing one in place."""
        inc = it.incident
        if inc.event_type == etype:
            return
        if inc.event_id is None:
            inc.event_id = f"{self.session_id}:{it.instance_id}:{inc.seq}"
            inc.event_type = etype
            timeline = inc.log + [{"t": round(t, 3), "what": f"{etype.value} raised"}]
            out.append(Output("event_opened", {
                "id": inc.event_id, "session_id": self.session_id, "instance_id": it.instance_id,
                "product_id": it.product_id, "type": etype.value,
                "status": "closed" if etype == EventType.MOVED_WITHIN_AREA else "open",
                "t_stream": round(t, 3), "incident_opened_at": round(inc.opened_at, 3),
                "reasons": reasons, "timeline": timeline, "nearby_person": inc.nearby_person,
                "last_box": list(it.last_measured_box) if it.last_measured_box else None,
            }))
        else:
            inc.event_type = etype
            self._event_update(inc, t, f"Escalated to {etype.value}", out, type=etype.value, reasons=reasons)

    def _event_update(self, inc: Incident, t: float, what: str, out: list[Output], **patch) -> None:
        if inc.event_id is None:
            return
        out.append(Output("event_updated", {"id": inc.event_id, "timeline_entry": {"t": round(t, 3), "what": what},
                                            **patch}))

    def _set(self, it: TrackedItem, lc: Lifecycle, vis: Visibility, t: float, reason: str,
             out: list[Output]) -> None:
        if lc == it.lifecycle and vis == it.visibility:
            return
        it.lifecycle, it.visibility = lc, vis
        out.append(Output("state", {"instance_id": it.instance_id, "product_id": it.product_id,
                                    "lifecycle": lc.value, "visibility": vis.value, "t": round(t, 3),
                                    "reason": reason}))

    def snapshot(self) -> list[dict]:
        return [{"instance_id": it.instance_id, "product_id": it.product_id, "lifecycle": it.lifecycle.value,
                 "visibility": it.visibility.value, "monitored": it.monitored,
                 "last_measured_t": None if it.last_measured_t == -math.inf else round(it.last_measured_t, 3),
                 "incident": None if it.incident is None else {
                     "reason": it.incident.reason, "opened_at": round(it.incident.opened_at, 3),
                     "event_id": it.incident.event_id, "nearby_person": it.incident.nearby_person}}
                for it in self.items.values()]
