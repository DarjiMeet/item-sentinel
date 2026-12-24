from app.config import Settings
from app.matching.matcher import ReferenceBank
from app.models import Detection
from app.vision.detector import one_box_per_object
from app.worker import Pipeline
from tests.fakes import ColorBlobDetector, HueEmbedder


def test_one_object_labelled_twice_keeps_only_the_confident_box():
    dets = [Detection((100, 100, 140, 200), 0.6, "water bottle"), Detection((102, 98, 141, 203), 0.4, "bottle"),
            Detection((300, 100, 340, 200), 0.3, "bottle")]  # a second, separate bottle
    assert [(d.category, d.conf) for d in one_box_per_object(dets)] == [("water bottle", 0.6), ("bottle", 0.3)]


def test_an_object_held_in_front_of_a_person_is_not_suppressed():
    dets = [Detection((0, 0, 400, 800), 0.9, "person"), Detection((150, 300, 220, 500), 0.3, "bottle"),
            Detection((140, 290, 230, 510), 0.35, "person")]  # overlapping people stay too
    assert sorted(d.category for d in one_box_per_object(dets)) == ["bottle", "person", "person"]


def test_detection_focuses_on_the_table_region_and_maps_boxes_back():
    seen = {}

    class Recorder(ColorBlobDetector):
        def detect(self, frame):
            seen["shape"] = frame.shape
            return [Detection((10, 20, 30, 40), 0.9, "bottle")]

    table = [(800, 400), (1100, 400), (1100, 600), (800, 600)]
    p = Pipeline("s", Settings(), Recorder(), HueEmbedder(), ReferenceBank({}, {}), (1920, 1080), table, 30)
    assert p.focus == (695, 330, 1205, 670)  # region plus a 35% margin each side
    assert p._detect(__import__("numpy").zeros((1080, 1920, 3), "uint8"))[0].box == (705, 350, 725, 370)
    assert seen["shape"] == (340, 510, 3)
    # A region covering most of the frame gains nothing: the whole frame is used.
    big = [(50, 50), (1870, 50), (1870, 1030), (50, 1030)]
    assert Pipeline("s", Settings(), Recorder(), HueEmbedder(), ReferenceBank({}, {}), (1920, 1080), big, 30).focus is None
