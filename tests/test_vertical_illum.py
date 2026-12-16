"""Unit tests for upper↔lower face luminance delta."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from app.vertical_illum import vertical_illumination_delta


def _landmarks_covering_frame():
    """Four normalized corners so bbox ≈ full image."""
    return [
        SimpleNamespace(x=0.05, y=0.05),
        SimpleNamespace(x=0.95, y=0.05),
        SimpleNamespace(x=0.05, y=0.95),
        SimpleNamespace(x=0.95, y=0.95),
    ]


def _vertical_gradient_bgr(side: int = 200) -> np.ndarray:
    """Bright top, dark bottom (strong up_lo)."""
    bgr = np.zeros((side, side, 3), dtype=np.uint8)
    for y in range(side):
        v = int(220 - (180 * y / max(side - 1, 1)))
        bgr[y, :, :] = (v, v, v)
    return bgr


def _flat_bgr(side: int = 200, value: int = 140) -> np.ndarray:
    return np.full((side, side, 3), value, dtype=np.uint8)


def test_vertical_gradient_reports_large_delta():
    out = vertical_illumination_delta(
        _vertical_gradient_bgr(), _landmarks_covering_frame()
    )
    assert out is not None
    assert out["delta_pct"] >= 15.0
    assert out["upper_L"] > out["lower_L"]


def test_flat_face_reports_near_zero_delta():
    out = vertical_illumination_delta(_flat_bgr(), _landmarks_covering_frame())
    assert out is not None
    assert out["delta_pct"] < 1.0


def test_none_without_landmarks():
    assert vertical_illumination_delta(_flat_bgr(), None) is None
    assert vertical_illumination_delta(_flat_bgr(), []) is None


def test_post_edit_vertical_fail_raises(monkeypatch):
    from app import config
    from app import main as main_mod

    monkeypatch.setattr(config, "EDIT_ILLUM_SCALAR_MIN", 68.0)
    monkeypatch.setattr(config, "EDIT_VERT_ILLUM_MAX", 15.0)
    monkeypatch.setattr(
        main_mod.ofiq_quality,
        "illumination_scalar",
        lambda bgr: {"scalar": 90.0, "raw": 0.7},
    )
    bad = {
        "delta_pct": 18.9,
        "upper_L": 180.0,
        "lower_L": 120.0,
    }
    monkeypatch.setattr(main_mod, "_vertical_meta_from_bgr", lambda bgr: bad)
    with pytest.raises(main_mod._LightingReject) as exc:
        main_mod._ensure_edit_lighting(
            _flat_bgr(64),
            {"stage": "edit"},
            lambda: (_flat_bgr(32), {"stage": "edit"}),
        )
    assert exc.value.vertical is not None
    assert exc.value.vertical["delta_pct"] == 18.9
