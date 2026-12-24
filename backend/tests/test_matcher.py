import numpy as np

from app.config import OTHER_CATEGORY, MatchingCfg
from app.matching.matcher import ReferenceBank, build_groups, categories_compatible
from app.models import MatchStatus
from app.vision.embedder import l2_normalize


def unit(*v):
    return l2_normalize(np.array(v, dtype=np.float32))


def bank(**kw):
    refs = {
        "red": np.stack([unit(1, 0, 0, 0), unit(0.95, 0.1, 0, 0), unit(0.9, 0, 0.1, 0)]),
        "blue": np.stack([unit(0, 1, 0, 0), unit(0.1, 0.95, 0, 0)]),
        "laptop": np.stack([unit(0, 0, 0, 1)]),
    }
    cats = {"red": "bottle", "blue": "bottle", "laptop": "laptop"}
    return ReferenceBank(refs, cats, [["bottle", "cup"]], MatchingCfg(**kw))


def test_accepts_clear_match_and_reports_similarity_not_probability():
    r = bank().match(unit(1, 0.02, 0, 0), "bottle")
    assert r.status == MatchStatus.ACCEPTED and r.product_id == "red"
    assert r.runner_up_id is not None and r.margin > 0.05


def test_unrelated_object_is_rejected_not_forced_to_nearest():
    r = bank().match(unit(0, 0, 1, 0), "bottle")
    assert r.status == MatchStatus.UNKNOWN and r.product_id is None


def test_ambiguous_between_two_products():
    r = bank().match(unit(1, 1, 0, 0), "bottle")
    assert r.status in (MatchStatus.AMBIGUOUS, MatchStatus.UNKNOWN) and r.product_id is None


def test_category_must_be_compatible():
    # A cross-label bar above 1 isolates the category rule (no look-alike is ever that strong).
    assert bank(any_label_threshold=1.01).match(unit(1, 0, 0, 0), "cup").status == MatchStatus.ACCEPTED  # same group
    assert bank(any_label_threshold=1.01).match(unit(1, 0, 0, 0), "laptop").product_id is None


def test_other_category_matches_any_detected_category_on_appearance():
    refs = {"stapler": np.stack([unit(0, 0, 1, 0)]), "red": np.stack([unit(1, 0, 0, 0)])}
    b = ReferenceBank(refs, {"stapler": OTHER_CATEGORY, "red": "bottle"}, [["bottle", "cup"]],
                      MatchingCfg(any_label_threshold=1.01))
    for detected_as in ("cell phone", "mouse", "bottle"):
        r = b.match(unit(0, 0, 1, 0), detected_as)
        assert r.status == MatchStatus.ACCEPTED and r.product_id == "stapler"
    assert b.match(unit(1, 0, 0, 0), "mouse").product_id is None  # regular products keep their category check


def test_open_vocabulary_labels_are_compatible_by_word_overlap():
    groups = build_groups([["bottle", "cup"]])
    assert categories_compatible("blue water bottle", "bottle", groups)
    assert categories_compatible("bottle", "water bottle", groups)
    assert categories_compatible("water bottle", "cup", groups)  # through the bottle/cup group
    assert not categories_compatible("pen", "pencil", groups)  # whole words, not substrings
    assert not categories_compatible("stapler", "bottle", groups)


def test_low_quality_crop_never_matches():
    assert bank().match(unit(1, 0, 0, 0), "bottle", quality_ok=False).status == MatchStatus.LOW_QUALITY


def test_top_k_mean_resists_single_accidental_view():
    refs = {"a": np.stack([unit(1, 0, 0), unit(0, 0, 1), unit(0, 0, 1)]), "b": np.stack([unit(0, 1, 0)])}
    b = ReferenceBank(refs, {"a": "bottle", "b": "bottle"}, cfg=MatchingCfg(top_k=3, accept_threshold=0.6))
    # One reference view coincides with the query, but the product as a whole does not.
    assert b.match(unit(1, 0, 0), "bottle").status == MatchStatus.UNKNOWN


def test_in_camera_views_are_not_diluted_by_unrelated_close_up_photos():
    photos = np.stack([unit(0, 1, 0, 0), unit(0, 0.9, 0.1, 0)])  # close-ups that look nothing like the live view
    camera = np.stack([unit(1, 0, 0, 0)])  # one view taught from the live camera
    b = ReferenceBank({"marker": [photos, camera], "other": np.stack([unit(0, 0, 0, 1)])}, {"marker": "pen", "other": "pen"})
    r = b.match(unit(1, 0.02, 0, 0), "pen")
    assert r.status == MatchStatus.ACCEPTED and r.product_id == "marker" and r.score > 0.9
    # Without the camera set, the same photos alone never match the live view.
    assert ReferenceBank({"marker": photos}, {"marker": "pen"}).match(unit(1, 0.02, 0, 0), "pen").product_id is None


# ---- noisy detector labels -------------------------------------------------------
def test_strong_look_alike_is_accepted_whatever_the_detector_called_it():
    # A remote lying flat, labelled "book" by the detector; it looks just like the product.
    r = bank().match(unit(0, 0, 0.02, 1), "book")
    assert r.status == MatchStatus.ACCEPTED and r.product_id == "laptop"


def test_weaker_match_under_an_unfitting_label_is_turned_down_and_says_why():
    r = bank().match(unit(0.5, 0, 0.3, 1), "book")  # ~0.85 to laptop at the default bar...
    strict = bank(any_label_threshold=0.95).match(unit(0.5, 0, 0.3, 1), "book")  # ...not enough here
    assert r.status == MatchStatus.ACCEPTED
    assert strict.status == MatchStatus.UNKNOWN and strict.wrong_label and strict.candidate_id == "laptop"


def test_label_learned_by_teaching_fits_the_product():
    refs = {"remote": np.stack([unit(0, 0, 0, 1)]), "red": np.stack([unit(1, 0, 0, 0)])}
    cats = {"remote": "remote", "red": "bottle"}
    q = unit(0, 0.6, 0, 1)  # a moderate match (~0.86) at a strict cross-label bar
    cfg = MatchingCfg(any_label_threshold=0.95)
    assert ReferenceBank(refs, cats, [], cfg).match(q, "book").status == MatchStatus.UNKNOWN
    taught = ReferenceBank(refs, cats, [], cfg, {"remote": ["book"]})
    r = taught.match(q, "book")
    assert r.status == MatchStatus.ACCEPTED and r.product_id == "remote"
