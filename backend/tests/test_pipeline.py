"""Full Pipeline (real ByteTrack, registry, engine) on synthetic frames with fake models."""
import numpy as np

from app.matching.matcher import ReferenceBank
from app.worker import Pipeline
from tests.fakes import ColorBlobDetector, HueEmbedder, Obj, reference_image, render

SIZE = (640, 400)


def make_bank(settings):
    emb = HueEmbedder()
    refs = {c: emb.embed([reference_image(c)]) for c in ("red", "blue")}
    return ReferenceBank(refs, {"red": "bottle", "blue": "bottle"}, [], settings.matching)


def red_box(t):
    if t < 4.0:
        return (100, 260, 150, 340)
    x = int(100 + 200 * (t - 4.0))  # carried right, out of the frame
    return (x, 260, x + 50, 340) if x < SIZE[0] - 5 else None


def scenario(t):
    objs = [Obj("blue", (400, 80, 450, 160)), Obj("green", (250, 80, 300, 160))]
    rb = red_box(t)
    if rb:
        objs.append(Obj("red", rb))
    persons = [(380, 40, 480, 220)] if 2.5 <= t < 3.2 else []  # person briefly in front of blue
    return objs, persons


def run(settings, scenario_fn, duration, fps=10.0, arm_at=1.5):
    pipe = Pipeline("t", settings, ColorBlobDetector(), HueEmbedder(), make_bank(settings), SIZE)
    rng = np.random.default_rng(0)
    opened, armed = [], False
    for i in range(int(duration * fps)):
        t = i / fps
        objs, persons = scenario_fn(t)
        if not armed and t >= arm_at:
            pipe.engine.arm(t)
            armed = True
        r = pipe.process(render(SIZE, objs, persons, rng), t)
        opened += [o.data for o in r.outputs if o.kind == "event_opened"]
    return pipe, opened


def test_removal_flagged_only_for_carried_item_and_unknown_never_named(fast_settings):
    pipe, opened = run(fast_settings, scenario, 9.0)
    assert [(e["product_id"], e["type"]) for e in opened] == [("red", "POSSIBLE_REMOVAL")]
    products = {i.product_id for i in pipe.registry.instances.values()}
    assert products == {"red", "blue"}  # green block stays unknown
    blue = next(it for it in pipe.engine.items.values() if it.product_id == "blue")
    assert blue.lifecycle.value == "PRESENT"


def test_static_scene_produces_no_events(fast_settings):
    _, opened = run(fast_settings, lambda t: ([Obj("red", (100, 260, 150, 340)), Obj("blue", (400, 80, 450, 160))],
                                              []), 8.0)
    assert opened == []


class FlakyDetector(ColorBlobDetector):
    """Stops reporting red after t=3 although it is still there (a detector miss)."""

    def __init__(self):
        self.t = 0.0

    def detect(self, frame):
        return [d for d in super().detect(frame) if not (self.t >= 3.0 and d.box[0] < 200)]


def test_detector_miss_on_a_resting_item_raises_nothing_when_it_is_still_there(fast_settings):
    det = FlakyDetector()
    pipe = Pipeline("t", fast_settings, det, HueEmbedder(), make_bank(fast_settings), SIZE)
    rng = np.random.default_rng(0)
    opened = []
    objs = [Obj("red", (100, 260, 150, 340)), Obj("blue", (400, 80, 450, 160))]
    for i in range(150):  # 15 s
        t = det.t = i / 10
        if i == 15:
            pipe.engine.arm(t)
        r = pipe.process(render(SIZE, objs, [], rng), t)
        opened += [o.data for o in r.outputs if o.kind == "event_opened"]
    red = next(it for it in pipe.engine.items.values() if it.product_id == "red")
    assert opened == [] and red.lifecycle.value == "PRESENT"  # was: Visibility lost after ~4 s


def test_item_gone_from_its_spot_is_still_reported(fast_settings):
    det = FlakyDetector()
    pipe = Pipeline("t", fast_settings, det, HueEmbedder(), make_bank(fast_settings), SIZE)
    rng = np.random.default_rng(0)
    opened = []
    for i in range(150):
        t = det.t = i / 10
        if i == 15:
            pipe.engine.arm(t)
        objs = [Obj("blue", (400, 80, 450, 160))] + ([Obj("red", (100, 260, 150, 340))] if t < 3.0 else [])
        r = pipe.process(render(SIZE, objs, [], rng), t)
        opened += [o.data for o in r.outputs if o.kind == "event_opened"]
    assert [(e["product_id"], e["type"]) for e in opened] == [("red", "VISIBILITY_LOST")]


def test_two_copies_of_a_product_are_both_monitored(fast_settings):
    def scene(t):
        objs = [Obj("red", (100, 260, 150, 340)), Obj("blue", (400, 80, 450, 160))]
        if t < 6.0:  # the second red copy is taken at t=6
            objs.append(Obj("red", (250, 260, 300, 340)))
        return objs, []

    pipe, opened = run(fast_settings, scene, 12.0)
    reds = [i for i in pipe.registry.instances.values() if i.product_id == "red"]
    assert len(reds) == 2
    label = pipe.label_for({"red": "Red bottle"})
    assert sorted(label(i.instance_id, "red") for i in reds) == ["Red bottle #1", "Red bottle #2"]
    assert [e["product_id"] for e in opened] == ["red"]  # an alert for the copy that went
    assert opened[0]["instance_id"] == next(i.instance_id for i in reds if i.box[0] == 250)
