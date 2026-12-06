import numpy as np

from app.baldness import (
    DEFAULT_CROWN_FACTOR,
    analyze_baldness,
    classify_gap_ratio,
    person_mask,
    silhouette_top_y,
)
from app.crop import _crop_attempts


def test_classify_never_marks_bald():
    a = classify_gap_ratio(0.20)
    assert a.is_bald is False
    assert a.crown_factor == 0.20


def test_classify_haired_gap():
    a = classify_gap_ratio(0.48)
    assert a.is_bald is False
    assert a.crown_factor == 0.48


def test_analyze_baldness_disabled():
    bgr = np.full((40, 32, 3), 200, dtype=np.uint8)
    a = analyze_baldness(bgr)
    assert a.is_bald is False
    assert a.source == "disabled"
    assert a.crown_factor == DEFAULT_CROWN_FACTOR


def test_silhouette_top_finds_head():
    bgr = np.full((200, 120, 3), 255, dtype=np.uint8)
    bgr[40:160, 30:90] = (40, 60, 90)
    top = silhouette_top_y(bgr, mid_x=60.0, half_width=25.0)
    assert top == 40.0
    mask = person_mask(bgr)
    assert bool(mask[40, 60])
    assert not bool(mask[10, 60])


def test_crop_attempts_ignores_bald_hint():
    bald = _crop_attempts({"is_bald": True, "crown_factor": 0.20, "gap_ratio": 0.20})
    haired = _crop_attempts({"is_bald": False, "crown_factor": 0.59, "gap_ratio": 0.59})
    assert bald == haired
    assert bald[0][0] == 0.45
