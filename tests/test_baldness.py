import numpy as np

from app.baldness import (
    DEFAULT_CROWN_FACTOR,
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


def test_silhouette_top_finds_head():
    bgr = np.full((200, 120, 3), 255, dtype=np.uint8)
    bgr[40:160, 30:90] = (40, 60, 90)
    top = silhouette_top_y(bgr, mid_x=60.0, half_width=25.0)
    assert top == 40.0
    mask = person_mask(bgr)
    assert bool(mask[40, 60])
    assert not bool(mask[10, 60])


def test_person_mask_keeps_textured_gray_hair():
    rng = np.random.default_rng(0)
    bgr = np.full((200, 120, 3), 255, dtype=np.uint8)
    hair = np.full((50, 60, 3), 215, dtype=np.uint8)
    hair = np.clip(
        hair.astype(np.int16) + rng.integers(-28, 28, hair.shape, dtype=np.int16),
        175,
        248,
    ).astype(np.uint8)
    bgr[30:80, 30:90] = hair
    mask = person_mask(bgr)
    assert bool(mask[45, 60])
    assert not bool(mask[10, 60])
    top = silhouette_top_y(bgr, mid_x=60.0, half_width=25.0)
    assert top is not None and top <= 35.0


def test_crop_attempts_uses_silhouette_hint_not_bald_grid():
    baldish = _crop_attempts(
        {"is_bald": True, "crown_factor": 0.20, "gap_ratio": 0.20}
    )
    # Even if meta says bald, first attempt uses the measured hint, not 0.22 bald grid.
    assert baldish[0][0] == 0.20
    # No dedicated bald-only ultra-small crowns forced first.
    haired = _crop_attempts(
        {"is_bald": False, "crown_factor": 0.59, "gap_ratio": 0.59}
    )
    assert haired[0][0] == 0.59
    assert haired[0][2] == 0.10


def test_crop_attempts_default_hint():
    attempts = _crop_attempts({"is_bald": False, "crown_factor": DEFAULT_CROWN_FACTOR})
    assert attempts[0][0] == DEFAULT_CROWN_FACTOR
