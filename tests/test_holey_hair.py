"""Holey-hair risk: light/low-chroma BiSeNet crown that Gemini eats on #FFF."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from app.holey_hair import assess_holey_hair_risk, is_holey_hair_risk

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "holey_hair"


def _jpgs(split: str) -> list[Path]:
    return sorted(
        p for p in (FIXTURES / split).glob("*.jpg") if not p.name.startswith("._")
    )


def test_holey_hair_fixtures_exist():
    assert len(_jpgs("positive")) >= 3, "need light-crown positives from prod"
    assert len(_jpgs("negative")) >= 5, "need dark-crown negatives from prod"
    assert (FIXTURES / "MANIFEST.json").is_file()


@pytest.mark.parametrize("path", _jpgs("positive"), ids=lambda p: p.stem)
def test_positive_holey_hair_risk(path: Path):
    bgr = cv2.imread(str(path))
    assert bgr is not None
    scores = assess_holey_hair_risk(bgr)
    assert scores["risk"] is True, (path.name, scores)
    assert is_holey_hair_risk(bgr) is True
    assert scores["crown_pix"] >= 1500
    assert scores["crown_light_frac"] >= 0.55
    assert 160.0 <= scores["crown_luma50"] <= 220.0
    assert scores["crown_chroma50"] <= 35.0


@pytest.mark.parametrize("path", _jpgs("negative"), ids=lambda p: p.stem)
def test_negative_holey_hair_risk(path: Path):
    bgr = cv2.imread(str(path))
    assert bgr is not None
    scores = assess_holey_hair_risk(bgr)
    assert scores["risk"] is False, (path.name, scores)
    assert is_holey_hair_risk(bgr) is False
