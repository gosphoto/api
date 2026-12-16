"""Gate branches for OFIQ uneven-lighting: reject / soft warn / pass / no-signal.

Runs validate_image on a known-good color fixture with the OFIQ measure
mocked to controlled scalars (models for OFIQ are not needed in CI).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app import config
from app import ofiq_quality
from app.gate import validate_image
from app.gate_warnings import WARNING_MESSAGES

FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "grayscale_gate"
    / "color_1.jpg"
)

REJECT_MESSAGE = (
    "Свет падает на лицо сбоку — Госуслуги такое не примут. "
    "Встаньте лицом к окну или источнику света и переснимите."
)


@pytest.fixture(autouse=True)
def _thresholds(monkeypatch):
    monkeypatch.setattr(config, "GATE_ILLUM_SCALAR_REJECT", 45.0)
    monkeypatch.setattr(config, "GATE_ILLUM_SCALAR_WARN", 65.0)
    # Keep face-blur gate out of the way for lighting assertions.
    monkeypatch.setattr(config, "GATE_FACE_BLUR_REJECT", 1.0)
    monkeypatch.setattr(config, "GATE_FACE_BLUR_WARN", 1.0)


def _mock_scalar(monkeypatch, value):
    monkeypatch.setattr(
        ofiq_quality,
        "illumination_scalar",
        lambda bgr: None if value is None else {"scalar": value, "raw": 0.05},
    )


def _gate():
    assert FIXTURE.is_file(), f"missing fixture {FIXTURE}"
    return validate_image(FIXTURE.read_bytes())


def test_extreme_side_light_is_rejected(monkeypatch):
    _mock_scalar(monkeypatch, 33.0)
    gate = _gate()
    assert gate.ok is False
    assert gate.reason == "uneven_lighting"
    assert gate.message == REJECT_MESSAGE
    assert gate.metrics["ofiq_illumination"]["scalar"] == 33.0


def test_borderline_light_warns_but_passes(monkeypatch):
    _mock_scalar(monkeypatch, 55.0)
    gate = _gate()
    assert gate.ok is True
    assert "uneven_lighting" in (gate.warnings or [])
    assert WARNING_MESSAGES["uneven_lighting"] in (gate.warning_message or "")
    assert gate.metrics["ofiq_illumination"]["scalar"] == 55.0


def test_even_light_passes_clean(monkeypatch):
    _mock_scalar(monkeypatch, 90.0)
    gate = _gate()
    assert gate.ok is True
    assert "uneven_lighting" not in (gate.warnings or [])
    assert gate.metrics["ofiq_illumination"]["scalar"] == 90.0


def test_no_signal_passes_without_metric(monkeypatch):
    _mock_scalar(monkeypatch, None)
    gate = _gate()
    assert gate.ok is True
    assert "ofiq_illumination" not in gate.metrics
