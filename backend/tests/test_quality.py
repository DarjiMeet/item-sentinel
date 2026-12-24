import numpy as np

from app.config import QualityCfg
from app.models import PersonObs
from app.vision.quality import assess, person_cover

ITEM = (100.0, 200.0, 140.0, 300.0)


def test_standing_next_to_an_item_does_not_cover_it_but_a_hand_on_it_does():
    # The person's box spans the item; their body (outline) is beside it.
    body = np.array([[150, 0], [260, 0], [260, 400], [150, 400]], np.float32)
    beside = PersonObs(1, (90.0, 0.0, 270.0, 400.0), body)
    assert person_cover(ITEM, PersonObs(1, beside.box)) > 0.9  # by box alone: "covered"
    assert person_cover(ITEM, beside) == 0.0
    reaching = PersonObs(1, beside.box, np.array([[150, 0], [260, 0], [260, 400], [150, 400], [150, 280],
                                                  [95, 280], [95, 230], [150, 230]], np.float32))
    assert 0.45 < person_cover(ITEM, reaching) < 0.55  # a hand across half of it


def test_quality_uses_outlines():
    frame = np.random.default_rng(0).integers(0, 255, (400, 400, 3), dtype=np.uint8)
    body = np.array([[150, 0], [260, 0], [260, 400], [150, 400]], np.float32)
    assert assess(frame, ITEM, [PersonObs(1, (90.0, 0.0, 270.0, 400.0), body)], QualityCfg()).ok
    assert not assess(frame, ITEM, [PersonObs(1, (90.0, 0.0, 270.0, 400.0))], QualityCfg()).ok
