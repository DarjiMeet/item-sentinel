import numpy as np

from app.vision.enroll import extract_reference
from tests.fakes import ColorBlobDetector, HueEmbedder, Obj, render


def photo(*objs):
    return render((400, 300), list(objs), [], np.random.default_rng(0))


def test_photo_with_two_copies_of_the_product_needs_no_manual_crop():
    img = photo(Obj("red", (60, 100, 140, 220)), Obj("red", (250, 95, 330, 215)))
    ex = extract_reference(img, ColorBlobDetector(), {"bottle"}, HueEmbedder())
    assert ex.status == "ok" and "copies" in ex.reason


def test_photo_with_two_different_items_still_asks_for_a_crop():
    img = photo(Obj("red", (60, 100, 140, 220)), Obj("blue", (250, 95, 330, 215)))
    ex = extract_reference(img, ColorBlobDetector(), {"bottle"}, HueEmbedder())
    assert ex.status == "needs_crop"
