"""Hard-reject black-and-white uploads; color portraits pass the chroma check."""

from __future__ import annotations

from pathlib import Path

import pytest

from app import config
from app import ofiq_quality
from app.gate import validate_image


@pytest.fixture(autouse=True)
def _no_lighting_signal(monkeypatch):
    """Isolate grayscale assertions from the OFIQ lighting gate.

    color_4.jpg is a valid COLOR fixture but genuinely side-lit (OFIQ
    scalar 35 — same band as the Gosuslugi-rejected Elena anchor), so the
    uneven_lighting gate would reject it for a reason unrelated to chroma.
    Lighting branches have their own tests (test_gate_lighting_reject.py).
    Soft fixtures (color_2 face_blur≈40) are covered by test_gate_blur.py.
    """
    monkeypatch.setattr(ofiq_quality, "illumination_scalar", lambda bgr: None)
    monkeypatch.setattr(
        "app.vertical_illum.vertical_illumination_delta",
        lambda bgr, landmarks, exclude_mask=None: None,
    )
    monkeypatch.setattr(config, "GATE_FACE_BLUR_REJECT", 1.0)
    monkeypatch.setattr(config, "GATE_FACE_BLUR_WARN", 1.0)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "grayscale_gate"

BW = [
    "bw_stepa.jpg",
    "bw_olga_pasha.jpg",
    "bw_2.jpg",
    "bw_3.jpg",
]
COLOR = [
    "color_1.jpg",
    "color_2.jpg",
    "color_3.jpg",
    "color_5.jpg",
    # Prod false-positive at MIN=14.0 (face_chroma_p90≈13.2): muted flash selfie.
    "color_muted_flash_selfie.jpg",
]

GRAYSCALE_MESSAGE = "Черно белое фото не допускается"


def _load(name: str) -> bytes:
    path = FIXTURES / name
    assert path.is_file(), f"missing fixture {path}"
    return path.read_bytes()


@pytest.mark.parametrize("name", BW)
def test_grayscale_photos_are_rejected(name: str):
    gate = validate_image(_load(name))
    assert gate.ok is False
    assert gate.reason == "grayscale"
    assert gate.message == GRAYSCALE_MESSAGE


@pytest.mark.parametrize("name", COLOR)
def test_color_photos_are_accepted(name: str):
    gate = validate_image(_load(name))
    assert gate.reason != "grayscale"
    assert gate.ok is True
    assert gate.reason is None


def test_color_4_passes_chroma_and_hair_on_cheek_is_not_rejected():
    gate = validate_image(_load("color_4.jpg"))
    assert gate.metrics["face_chroma_p90"] > 0
    assert gate.ok is True
    assert gate.reason is None
    readiness = (gate.metrics or {}).get("readiness") or {}
    if readiness.get("ready"):
        # Pure-white frame: BiSeNet / hair-on-cheek overlay is skipped.
        assert "bangs" not in (gate.metrics or {})
        assert gate.bisenet_mask_png is None
        assert gate.bisenet_overlay_png is None
        return
    assert gate.metrics["bangs"]["bangs_on_brows"] is False
    assert gate.metrics["bangs"]["hair_on_cheek"] is True
    assert gate.bisenet_mask_png and gate.bisenet_overlay_png
