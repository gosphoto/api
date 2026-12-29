"""Vertical-lighting reject is rechecked with a stubbed SAM 3 beard mask."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app import config
from app import ofiq_quality
from app import replicate_sam3
from app.gate import validate_image
from app.replicate_sam3 import ReplicateSam3Error

FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "grayscale_gate"
    / "color_1.jpg"
)


@pytest.fixture(autouse=True)
def _thresholds(monkeypatch):
    monkeypatch.setattr(config, "GATE_ILLUM_SCALAR_REJECT", 45.0)
    monkeypatch.setattr(config, "GATE_ILLUM_SCALAR_WARN", 65.0)
    monkeypatch.setattr(config, "GATE_VERT_ILLUM_REJECT", 16.5)
    monkeypatch.setattr(config, "GATE_VERT_ILLUM_WARN", 11.0)
    monkeypatch.setattr(config, "GATE_FACE_BLUR_REJECT", 1.0)
    monkeypatch.setattr(config, "GATE_FACE_BLUR_WARN", 1.0)
    monkeypatch.setattr(config, "GATE_BEARD_SAM3", True)
    monkeypatch.setattr(config, "REPLICATE_API_TOKEN", "test-token")
    monkeypatch.setattr(
        ofiq_quality,
        "quality_signals",
        lambda bgr: {
            "illumination": {"scalar": 90.0, "raw": 0.05},
            "head_pose": None,
        },
    )


def _mock_vertical(monkeypatch, raw, masked):
    from app import vertical_illum

    def _delta(bgr, landmarks, exclude_mask=None):
        value = masked if exclude_mask is not None else raw
        if value is None:
            return None
        return {
            "delta_pct": float(value),
            "upper_L": 160.0,
            "lower_L": 150.0,
        }

    monkeypatch.setattr(vertical_illum, "vertical_illumination_delta", _delta)


def _stub_mask(monkeypatch, *, fail: Exception | None = None):
    calls = {"n": 0}

    def _segment(bgr):
        calls["n"] += 1
        if fail is not None:
            raise fail
        mask = np.zeros(bgr.shape[:2], dtype=bool)
        mask[bgr.shape[0] // 2 :, :] = True
        return mask, {"elapsed_sec": 1.2, "scores": [0.93, 0.6], "mask_frac": 0.2}

    monkeypatch.setattr(replicate_sam3, "segment_facial_hair", _segment)
    return calls


def _gate():
    assert FIXTURE.is_file(), f"missing fixture {FIXTURE}"
    return validate_image(FIXTURE.read_bytes())


def test_beard_mask_below_threshold_passes(monkeypatch):
    _mock_vertical(monkeypatch, raw=17.0, masked=5.0)
    calls = _stub_mask(monkeypatch)
    gate = _gate()
    assert calls["n"] == 1
    assert gate.ok is True
    beard = gate.metrics["vertical_illumination_beard"]
    assert beard["original_delta_pct"] == 17.0
    assert beard["no_beard_delta_pct"] == 5.0
    assert beard["passed"] is True
    assert "excluded_frac" in beard
    assert beard["elapsed_sec"] == 1.2


def test_mask_that_stays_above_threshold_rejects(monkeypatch):
    _mock_vertical(monkeypatch, raw=17.0, masked=17.0)
    _stub_mask(monkeypatch)
    gate = _gate()
    assert gate.ok is False
    assert gate.reason == "uneven_lighting"
    assert gate.beard_mask_png is not None
    assert gate.metrics["vertical_illumination_beard"]["passed"] is False


def test_sam_error_keeps_reject(monkeypatch):
    _mock_vertical(monkeypatch, raw=17.0, masked=5.0)
    _stub_mask(monkeypatch, fail=ReplicateSam3Error("SAM 3 timed out"))
    gate = _gate()
    assert gate.ok is False
    assert gate.reason == "uneven_lighting"
    assert "timed out" in gate.metrics["vertical_illumination_beard"]["error"]


def test_empty_mask_keeps_reject(monkeypatch):
    _mock_vertical(monkeypatch, raw=17.0, masked=5.0)
    _stub_mask(monkeypatch, fail=ReplicateSam3Error("SAM 3 returned an empty beard mask"))
    gate = _gate()
    assert gate.ok is False
    assert "empty beard mask" in gate.metrics["vertical_illumination_beard"]["error"]


def test_mask_covering_lower_band_keeps_reject(monkeypatch):
    _mock_vertical(monkeypatch, raw=17.0, masked=None)
    _stub_mask(monkeypatch)
    gate = _gate()
    assert gate.ok is False
    beard = gate.metrics["vertical_illumination_beard"]
    assert beard["remeasured"] is False
    assert beard["no_beard_delta_pct"] is None


def test_even_light_does_not_call_sam(monkeypatch):
    _mock_vertical(monkeypatch, raw=3.0, masked=1.0)
    calls = _stub_mask(monkeypatch)
    gate = _gate()
    assert gate.ok is True
    assert calls["n"] == 0
    assert "vertical_illumination_beard" not in gate.metrics


def test_passed_recheck_uses_no_beard_delta_for_warning(monkeypatch):
    _mock_vertical(monkeypatch, raw=17.0, masked=12.0)
    _stub_mask(monkeypatch)
    gate = _gate()
    assert gate.ok is True
    assert "uneven_lighting" in (gate.warnings or [])
