from app.config import TrackingCfg
from app.models import MatchResult, MatchStatus, TrackObs
from app.tracking.registry import InstanceRegistry

CFG = TrackingCfg(confirm_window_s=2.0, confirm_min_votes=3, max_gap_s=4.0, contradict_votes=3)


def acc(pid, score=0.8):
    return MatchResult(MatchStatus.ACCEPTED, pid, score)


def unk():
    return MatchResult(MatchStatus.UNKNOWN, None, 0.2)


def low():
    return MatchResult(MatchStatus.LOW_QUALITY, None, 0.0)


def ob(tid, box, match=None, q=True):
    return TrackObs(tid, box, 0.9, "bottle", q, [], match)


BOX = (100, 100, 140, 180)


def confirm(reg, tid=1, pid="red", box=BOX, t0=0.0):
    for k in range(3):
        out = reg.update(t0 + 0.3 * k, [ob(tid, box, acc(pid))])
    return out


def test_identity_requires_several_consistent_votes():
    reg = InstanceRegistry(CFG, (640, 480))
    assert reg.update(0.0, [ob(1, BOX, acc("red"))]) == []
    assert reg.update(0.3, [ob(1, BOX, acc("red"))]) == []
    out = reg.update(0.6, [ob(1, BOX, acc("red"))])
    assert len(out) == 1 and out[0].product_id == "red" and out[0].measured


def test_mixed_votes_do_not_confirm():
    reg = InstanceRegistry(CFG, (640, 480))
    for k, m in enumerate([acc("red"), acc("blue"), acc("red"), acc("blue"), acc("red")]):
        out = reg.update(0.2 * k, [ob(1, BOX, m)])
    assert out == []


def test_short_gap_reconnects_new_tracker_id_to_same_instance():
    reg = InstanceRegistry(CFG, (640, 480))
    iid = confirm(reg)[0].instance_id
    gap = reg.update(1.5, [])  # obstruction: no measurement
    assert not gap[0].measured and gap[0].uncertainty_px > 0
    out = reg.update(2.0, [ob(7, (104, 102, 144, 182), acc("red"))])
    assert out[0].instance_id == iid and out[0].measured and out[0].reattached == "short_gap"
    assert reg.instances[iid].tracker_history == [1, 7]


def test_prediction_is_never_a_measurement_and_uncertainty_grows():
    reg = InstanceRegistry(CFG, (640, 480))
    confirm(reg)
    a = reg.update(1.0, [])[0]
    b = reg.update(2.0, [])[0]
    assert not a.measured and not b.measured and b.uncertainty_px > a.uncertainty_px
    assert a.box == BOX  # Last Seen box, not extrapolated


def test_far_reappearance_needs_full_confirmation():
    reg = InstanceRegistry(CFG, (640, 480))
    iid = confirm(reg)[0].instance_id
    far = (560, 380, 600, 460)
    out = reg.update(0.9, [ob(9, far, acc("red"))])
    assert not out[0].measured  # one acceptance is not enough for an infeasible jump
    reg.update(1.2, [ob(9, far, acc("red"))])
    out = reg.update(1.5, [ob(9, far, acc("red"))])
    assert out[0].instance_id == iid and out[0].measured and out[0].reattached == "reacquired"


def test_two_similar_candidates_stay_ambiguous_when_products_are_single_items():
    reg = InstanceRegistry(CFG.model_copy(update={"max_instances_per_product": 1}), (640, 480))
    confirm(reg)
    reg.update(1.5, [])
    out = reg.update(2.0, [ob(5, (110, 100, 150, 180), acc("red")), ob(6, (90, 100, 130, 180), acc("red"))])
    assert not out[0].measured
    assert reg.tracks[5].ambiguous and reg.tracks[6].ambiguous


def test_low_quality_crops_never_overturn_label():
    reg = InstanceRegistry(CFG, (640, 480))
    confirm(reg)
    for k in range(10):
        out = reg.update(1.0 + 0.3 * k, [ob(1, BOX, low(), q=False)])
    assert out[0].measured and out[0].product_id == "red"


def test_consistent_clear_contradiction_detaches_label():
    reg = InstanceRegistry(CFG, (640, 480))
    confirm(reg)
    for k in range(3):
        out = reg.update(1.0 + 0.3 * k, [ob(1, BOX, unk())])
    assert not out[0].measured  # stops asserting the identity


# ---- copies: several identical items of one product ------------------------------
LEFT, RIGHT = (100, 100, 140, 180), (400, 100, 440, 180)


def two_copies():
    reg = InstanceRegistry(CFG, (640, 480))
    for k in range(3):
        out = reg.update(0.3 * k, [ob(1, LEFT, acc("red")), ob(2, RIGHT, acc("red"))])
    return reg, out


def test_every_copy_of_a_product_is_its_own_instance():
    reg, out = two_copies()
    assert len(out) == 2 and {o.product_id for o in out} == {"red"} and all(o.measured for o in out)
    assert len({o.instance_id for o in out}) == 2


def test_copies_hidden_together_are_picked_up_again_by_position():
    reg, out = two_copies()
    by_box = {o.box: o.instance_id for o in out}
    reg.update(1.5, [])  # a hand covers both
    out = reg.update(2.0, [ob(8, (402, 101, 442, 181), acc("red")), ob(7, (101, 99, 141, 179), acc("red"))])
    assert all(o.measured for o in out)
    assert {o.box: o.instance_id for o in out}[(101, 99, 141, 179)] == by_box[LEFT]


def test_a_copy_appearing_elsewhere_never_takes_over_a_missing_copy():
    reg, out = two_copies()
    left_id = next(o.instance_id for o in out if o.box == LEFT)
    for k in range(4):  # the left copy is gone; a third copy is put down far away
        out = reg.update(1.0 + 0.3 * k, [ob(2, RIGHT, acc("red")), ob(3, (300, 380, 340, 460), acc("red"))])
    left = next(o for o in out if o.instance_id == left_id)
    assert not left.measured and len(out) == 3  # still missing; the newcomer is a new instance


def test_a_single_item_moved_while_hidden_is_still_reacquired():
    reg = InstanceRegistry(CFG, (640, 480))
    iid = confirm(reg)[0].instance_id
    far = (560, 380, 600, 460)
    for k in range(3):
        out = reg.update(2.0 + 0.3 * k, [ob(9, far, acc("red"))])
    assert out[0].instance_id == iid and out[0].measured
