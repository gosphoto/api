"""Blur gate: subject trash floor + face-normalized Laplacian."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app import config
from app import ofiq_quality
from app.gate import _blur_score, _face_blur_score, validate_image
from app.gate_warnings import WARNING_MESSAGES, soft_warning_for_face_blur

FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "grayscale_gate"
    / "color_1.jpg"
)


def _studio_cutout(*, sharp: bool) -> np.ndarray:
    h, w = 1600, 1244
    bgr = np.full((h, w, 3), 255, dtype=np.uint8)
    y0, y1, x0, x1 = 80, 1100, 280, 964
    face = np.full((y1 - y0, x1 - x0, 3), (160, 175, 200), dtype=np.uint8)
    noise = np.random.default_rng(0).integers(0, 40, face.shape, dtype=np.uint8)
    face = cv2.add(face, noise)
    bgr[y0:y1, x0:x1] = face
    if not sharp:
        bgr = cv2.GaussianBlur(bgr, (21, 21), 0)
    return bgr


def _full_frame_laplacian(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _grid_landmarks(nx: int = 8, ny: int = 10):
    """Normalized landmarks covering a central face oval."""
    pts = []
    for yi in range(ny):
        for xi in range(nx):
            pts.append(
                SimpleNamespace(
                    x=0.30 + 0.40 * xi / max(nx - 1, 1),
                    y=0.20 + 0.55 * yi / max(ny - 1, 1),
                )
            )
    return pts


def test_studio_white_backdrop_is_ignored():
    bgr = _studio_cutout(sharp=True)
    subject = _blur_score(bgr)
    whole = _full_frame_laplacian(bgr)
    assert subject > whole
    assert subject >= config.MIN_BLUR_VARIANCE


def test_really_blurry_studio_cutout_subject_score_is_low():
    bgr = _studio_cutout(sharp=False)
    assert _blur_score(bgr) < config.MIN_BLUR_VARIANCE


def test_face_blur_drops_after_gaussian():
    bgr = _studio_cutout(sharp=True)
    lm = _grid_landmarks()
    sharp = _face_blur_score(bgr, lm)
    soft = _face_blur_score(cv2.GaussianBlur(bgr, (31, 31), 0), lm)
    assert sharp is not None and soft is not None
    assert sharp > soft
    assert soft < config.GATE_FACE_BLUR_REJECT


def test_soft_warning_for_face_blur_band():
    warnings, message = soft_warning_for_face_blur(60.0, threshold=80.0)
    assert warnings == ["blur_soft"]
    assert message and "мягкое" in message
    none_w, none_m = soft_warning_for_face_blur(120.0, threshold=80.0)
    assert none_w == []
    assert none_m is None
    assert soft_warning_for_face_blur(None) == ([], None)


@pytest.fixture(autouse=True)
def _face_blur_thresholds(monkeypatch):
    monkeypatch.setattr(config, "GATE_FACE_BLUR_REJECT", 51.0)
    monkeypatch.setattr(config, "GATE_FACE_BLUR_WARN", 80.0)
    monkeypatch.setattr(
        ofiq_quality,
        "illumination_scalar",
        lambda bgr: {"scalar": 90.0, "raw": 0.7},
    )
    # color_1.jpg has strong upper↔lower fill; isolate from vertical gate.
    monkeypatch.setattr(
        "app.vertical_illum.vertical_illumination_delta",
        lambda bgr, landmarks, exclude_mask=None: {
            "delta_pct": 3.0,
            "upper_L": 140.0,
            "lower_L": 136.0,
        },
    )


def test_face_blur_reject_via_validate(monkeypatch):
    assert FIXTURE.is_file()
    monkeypatch.setattr(
        "app.gate._face_blur_score",
        lambda bgr, landmarks: 40.0,
    )
    gate = validate_image(FIXTURE.read_bytes())
    assert gate.ok is False
    assert gate.reason == "blur"
    assert gate.metrics.get("face_blur") == 40.0
    assert "размыто" in gate.message.lower()


def test_face_blur_warn_via_validate(monkeypatch):
    assert FIXTURE.is_file()
    monkeypatch.setattr(
        "app.gate._face_blur_score",
        lambda bgr, landmarks: 60.0,
    )
    gate = validate_image(FIXTURE.read_bytes())
    assert gate.ok is True
    assert gate.metrics.get("face_blur") == 60.0
    assert "blur_soft" in (gate.warnings or [])
    assert WARNING_MESSAGES["blur_soft"] in (gate.warning_message or "")


def test_face_blur_pass_clean(monkeypatch):
    assert FIXTURE.is_file()
    monkeypatch.setattr(
        "app.gate._face_blur_score",
        lambda bgr, landmarks: 150.0,
    )
    gate = validate_image(FIXTURE.read_bytes())
    assert gate.ok is True
    assert "blur_soft" not in (gate.warnings or [])
    assert gate.metrics.get("face_blur") == 150.0


def test_face_blur_disabled_when_zero(monkeypatch):
    assert FIXTURE.is_file()
    monkeypatch.setattr(config, "GATE_FACE_BLUR_REJECT", 0.0)
    monkeypatch.setattr(config, "GATE_FACE_BLUR_WARN", 0.0)
    monkeypatch.setattr(
        "app.gate._face_blur_score",
        lambda bgr, landmarks: 40.0,
    )
    gate = validate_image(FIXTURE.read_bytes())
    assert gate.ok is True
    assert gate.reason is None
    assert "blur_soft" not in (gate.warnings or [])
    assert gate.metrics.get("face_blur") == 40.0
