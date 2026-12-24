"""Event-engine behavior for every row of the brief's validation table, driven by
scripted registry observations (no models involved)."""
import pytest

from app.config import EventCfg
from app.events.engine import EventEngine
from app.models import InstanceObs, PersonObs

CFG = EventCfg(baseline_stable_s=1.0, unobserved_grace_s=1.0, verify_delay_s=3.0, min_clear_obs=3,
               settle_s=2.0, exit_confirm_s=1.0, needs_review_after_s=30.0)
BOX = (200, 200, 240, 280)
MOVED = (320, 200, 360, 280)
OUTSIDE = (630, 200, 670, 280)  # center beyond the right edge inset of a 640-wide frame


class Sim:
    def __init__(self, arm=True):
        self.e = EventEngine("s1", CFG, (640, 480))
        self.t = 0.0
        self.opened, self.updated, self.states = [], [], []
        if arm:
            self.run(2.0, BOX)
            self.collect(self.e.arm(self.t))

    def collect(self, outs):
        for o in outs:
            {"event_opened": self.opened, "event_updated": self.updated, "state": self.states}[o.kind].append(o.data)

    def run(self, dur, box=None, persons=(), others=(), cam=True, dt=0.25, iid="red-inst-01", spot=None):
        """`spot`: what a spot check of the resting position would find (similarity), if any."""
        end = self.t + dur
        while self.t < end - 1e-9:
            obs = [InstanceObs(iid, "red", box is not None, box or BOX, self.t, 10.0, 1 if box else None)]
            due = self.e.spot_check_candidates(self.t)
            spots = {i: spot for i, _ in due} if spot is not None else None
            self.collect(self.e.step(self.t, obs, [PersonObs(i + 1, p) for i, p in enumerate(persons)],
                                     list(others), cam, spots))
            self.t += dt

    @property
    def lifecycle(self):
        return next(iter(self.e.items.values())).lifecycle.value

    def types(self):
        return [ev["type"] for ev in self.opened]


def test_stationary_object_stays_present():
    s = Sim()
    s.run(20, BOX)
    assert s.opened == [] and s.lifecycle == "PRESENT"


def test_person_passing_in_front_is_temporary_obstruction():
    s = Sim()
    s.run(4, None, persons=[(150, 100, 300, 400)])
    assert s.lifecycle == "PENDING_VERIFICATION"
    assert next(iter(s.e.items.values())).visibility.value == "possibly_occluded"
    s.run(3, BOX)
    assert s.opened == [] and s.lifecycle == "PRESENT"


def test_pickup_and_immediate_return_cancels_incident():
    s = Sim()
    s.run(1.5, MOVED)
    assert s.lifecycle == "MOVING"
    s.run(3, BOX)
    assert s.opened == [] and s.lifecycle == "PRESENT"
    assert s.e.items["red-inst-01"].incident is None


def test_move_within_area():
    s = Sim()
    s.run(4, MOVED)
    assert s.types() == ["MOVED_WITHIN_AREA"] and s.lifecycle == "PRESENT"
    s.run(10, MOVED)  # new resting position; no further events
    assert len(s.opened) == 1


def test_measured_exit_from_area_is_possible_removal():
    s = Sim()
    s.run(0.5, MOVED)
    s.run(0.5, OUTSIDE)
    s.run(5, None)
    assert s.types() == ["POSSIBLE_REMOVAL"]
    assert "leaving the monitored area" in s.opened[0]["reasons"][0]
    assert s.lifecycle == "POSSIBLE_REMOVAL"


def test_observed_departure_then_clear_vacated_view_is_possible_removal():
    s = Sim()
    s.run(0.5, MOVED)
    s.run(1.5, None, persons=[(300, 100, 450, 400)])  # carried off while hand/person overlaps
    assert s.opened == []
    s.run(5, None)  # person gone, location clear
    assert s.types() == ["POSSIBLE_REMOVAL"]
    assert s.opened[0]["nearby_person"] == "person-1"


def test_detector_failure_without_departure_is_unresolved_not_removal():
    s = Sim()
    s.run(8, None)
    assert s.types() == ["VISIBILITY_LOST"] and s.lifecycle == "UNRESOLVED"


def test_unidentified_object_at_rest_location_blocks_clear_verification():
    s = Sim()
    s.run(8, None, others=[(202, 202, 238, 278)])  # something is there but not recognized
    assert s.opened == [] and s.lifecycle == "PENDING_VERIFICATION"


def test_long_obstruction_needs_review_not_removal():
    s = Sim()
    s.run(35, None, persons=[(150, 100, 300, 400)])
    assert s.types() == ["NEEDS_REVIEW"] and s.lifecycle == "UNRESOLVED"


def test_return_after_alert_appends_to_original_event():
    s = Sim()
    s.run(0.5, MOVED)
    s.run(6, None)
    assert s.types() == ["POSSIBLE_REMOVAL"]
    s.run(1, BOX)
    assert s.lifecycle == "RETURNED"
    assert s.updated[-1]["status"] == "returned" and s.updated[-1]["id"] == s.opened[0]["id"]
    s.run(3, BOX)
    assert s.lifecycle == "PRESENT" and len(s.opened) == 1


def test_camera_unavailable_suspends_decisions():
    s = Sim()
    s.run(20, None, cam=False)
    assert s.opened == []
    assert next(iter(s.e.items.values())).visibility.value == "camera_unavailable"
    s.run(2, BOX)
    assert s.opened == [] and s.lifecycle == "PRESENT"


def test_one_event_per_incident():
    s = Sim()
    s.run(0.5, MOVED)
    s.run(60, None)
    assert s.types() == ["POSSIBLE_REMOVAL"]


@pytest.mark.parametrize("dt", [0.1, 0.25, 1.0])
def test_timers_use_timestamps_not_frame_counts(dt):
    s = Sim()
    s.run(8, None, dt=dt)
    assert s.types() == ["VISIBILITY_LOST"]
    t_decided = s.opened[0]["t_stream"]
    # grace (1s) + verify delay (3s) after the last baseline sighting at t=1.75, quantized by dt
    last_seen = 1.75
    assert last_seen + 1.0 + 3.0 - 0.01 <= t_decided <= last_seen + 1.0 + 3.0 + 2 * dt + 0.01


def test_item_absent_at_arming_is_not_monitored_and_late_item_is_baselined_silently():
    s = Sim(arm=False)
    s.collect(s.e.arm(0.0))
    assert s.e.items == {}
    s.run(3, BOX)
    it = s.e.items["red-inst-01"]
    assert it.monitored and s.lifecycle == "PRESENT" and s.opened == []


def test_no_events_before_arming():
    s = Sim(arm=False)
    s.run(2, BOX)
    s.run(10, None)
    assert s.opened == []


# ---- spot checks: is it still where it rests? ----------------------------------------
STILL_THERE, EMPTY = 0.95, 0.3


def test_detector_missing_a_resting_item_is_no_incident_when_its_spot_still_shows_it():
    s = Sim()
    s.run(40, None, spot=STILL_THERE)  # the detector never sees it again, but it is plainly there
    assert s.opened == [] and s.lifecycle == "PRESENT"
    assert s.e.items["red-inst-01"].incident is None


def test_item_taken_while_covered_by_a_person_is_possible_removal_with_the_moment_it_was_last_seen():
    s = Sim()
    s.run(2, BOX)
    last_seen = s.t - 0.25
    s.run(8, None, persons=[(150, 100, 300, 400)])  # someone stands over it for 8 s
    s.run(6, None, spot=EMPTY)  # they leave; its spot is empty
    assert s.types() == ["POSSIBLE_REMOVAL"]
    ev = s.opened[0]
    assert ev["incident_opened_at"] == pytest.approx(last_seen)
    assert ev["t_stream"] - ev["incident_opened_at"] > 8  # the alert comes long after the moment
    assert any("appearance" in r for r in ev["reasons"]) and ev["nearby_person"] == "person-1"


def test_item_vanishing_with_nobody_near_stays_visibility_lost():
    s = Sim()
    s.run(10, None, spot=EMPTY)
    assert s.types() == ["VISIBILITY_LOST"]


def test_alert_is_marked_returned_when_its_spot_shows_it_again():
    s = Sim()
    s.run(2, None, persons=[(150, 100, 300, 400)])
    s.run(6, None, spot=EMPTY)
    assert s.types() == ["POSSIBLE_REMOVAL"]
    s.run(2, None, spot=STILL_THERE)
    assert s.updated[-1]["status"] == "returned" and s.lifecycle == "RETURNED"


def test_open_incident_start_is_reported_so_footage_is_kept():
    s = Sim()
    assert s.e.earliest_open_incident() is None
    s.run(3, None, persons=[(150, 100, 300, 400)])
    assert s.e.earliest_open_incident() is not None and s.e.earliest_open_incident() < s.t - 2
