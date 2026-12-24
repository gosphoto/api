"""Unit tests for OFIQ HeadPoseYaw/HeadPosePitch extraction and gate branches."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app import config
from app import ofiq_quality
from app.gate import validate_image
from app.gate_warnings import WARNING_MESSAGES, soft_warning_for_head_pose

FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "grayscale_gate"
    / "color_1.jpg"
)


def _bgr(side: int = 64) -> np.ndarray:
    return np.full((side, side, 3), 127, dtype=np.uint8)


class _FakeOFIQ:
    def __init__(self, vec):
        self._vec = vec

    def vector_quality(self, rgb, include_raw=False):
        assert include_raw is True
        return self._vec


def test_quality_signals_extracts_illumination_and_head_pose(monkeypatch):
    monkeypatch.setattr(config, "OFIQ_ENABLED", True)
    fake = _FakeOFIQ(
        {
            "IlluminationUniformity": {"scalar": 82.0, "raw": 0.45},
            "HeadPoseYaw": {"scalar": 99.0, "raw": -2.35},
            "HeadPosePitch": {"scalar": 96.0, "raw": 6.6},
            "HeadPoseRoll": {"scalar": 100.0, "raw": 0.4},
        }
    )
    monkeypatch.setattr(ofiq_quality, "_get_ofiq", lambda: fake)
    sig = ofiq_quality.quality_signals(_bgr())
    assert sig is not None
    assert sig["illumination"] == {"scalar": 82.0, "raw": pytest.approx(0.45)}
    assert sig["head_pose"] == {
        "yaw_deg": pytest.approx(-2.35),
        "yaw_scalar": 99.0,
        "pitch_deg": pytest.approx(6.6),
        "pitch_scalar": 96.0,
        "roll_deg": pytest.approx(0.4),
        "roll_scalar": 100.0,
    }


def test_soft_warning_for_head_pose():
    assert soft_warning_for_head_pose(None, None) == ([], None)
    assert soft_warning_for_head_pose(3.0, -2.0, pitch_threshold=5.5, yaw_threshold=5.0) == ([], None)
    w, msg = soft_warning_for_head_pose(6.6, 0.8, pitch_threshold=5.5, yaw_threshold=5.0)
    assert w == ["pose_borderline"]
    assert msg == WARNING_MESSAGES["pose_borderline"]
    w2, _ = soft_warning_for_head_pose(1.0, -5.2, pitch_threshold=5.5, yaw_threshold=5.0)
    assert w2 == ["pose_borderline"]


@pytest.fixture
def _pose_gate_env(monkeypatch):
    monkeypatch.setattr(config, "GATE_OFIQ_PITCH_REJECT", 10.0)
    monkeypatch.setattr(config, "GATE_OFIQ_PITCH_WARN", 5.5)
    monkeypatch.setattr(config, "GATE_OFIQ_YAW_REJECT", 8.0)
    monkeypatch.setattr(config, "GATE_OFIQ_YAW_WARN", 5.0)
    monkeypatch.setattr(config, "GATE_FACE_BLUR_REJECT", 1.0)
    monkeypatch.setattr(config, "GATE_FACE_BLUR_WARN", 1.0)
    monkeypatch.setattr(config, "GATE_VERT_ILLUM_REJECT", 99.0)
    monkeypatch.setattr(config, "GATE_VERT_ILLUM_WARN", 99.0)


def _mock_pose(monkeypatch, yaw_deg: float | None, pitch_deg: float | None):
    if yaw_deg is None and pitch_deg is None:
        monkeypatch.setattr(ofiq_quality, "quality_signals", lambda bgr: None)
        return
    monkeypatch.setattr(
        ofiq_quality,
        "quality_signals",
        lambda bgr: {
            "illumination": {"scalar": 90.0, "raw": 0.6},
            "head_pose": {
                "yaw_deg": float(yaw_deg),
                "yaw_scalar": 95.0,
                "pitch_deg": float(pitch_deg),
                "pitch_scalar": 95.0,
                "roll_deg": 0.5,
                "roll_scalar": 100.0,
            },
        },
    )


def _gate():
    assert FIXTURE.is_file(), f"missing fixture {FIXTURE}"
    return validate_image(FIXTURE.read_bytes())


@pytest.mark.usefixtures("_pose_gate_env")
def test_extreme_pitch_is_rejected(monkeypatch):
    _mock_pose(monkeypatch, yaw_deg=1.0, pitch_deg=11.5)
    gate = _gate()
    assert gate.ok is False
    assert gate.reason == "pose_pitch"
    assert gate.metrics["ofiq_pose"]["pitch_deg"] == 11.5


@pytest.mark.usefixtures("_pose_gate_env")
def test_extreme_yaw_is_rejected(monkeypatch):
    _mock_pose(monkeypatch, yaw_deg=-9.2, pitch_deg=2.0)
    gate = _gate()
    assert gate.ok is False
    assert gate.reason == "pose_yaw"
    assert gate.metrics["ofiq_pose"]["yaw_deg"] == -9.2


@pytest.mark.usefixtures("_pose_gate_env")
def test_ofiq_yaw_reject_disabled_when_zero(monkeypatch):
    monkeypatch.setattr(config, "GATE_OFIQ_YAW_REJECT", 0.0)
    _mock_pose(monkeypatch, yaw_deg=-23.2, pitch_deg=2.0)
    gate = _gate()
    assert gate.reason != "pose_yaw"


@pytest.mark.usefixtures("_pose_gate_env")
def test_ofiq_pitch_reject_disabled_when_zero(monkeypatch):
    monkeypatch.setattr(config, "GATE_OFIQ_PITCH_REJECT", 0.0)
    _mock_pose(monkeypatch, yaw_deg=1.0, pitch_deg=18.5)
    gate = _gate()
    assert gate.reason != "pose_pitch"


@pytest.mark.usefixtures("_pose_gate_env")
def test_borderline_pitch_passes_without_warning(monkeypatch):
    _mock_pose(monkeypatch, yaw_deg=0.8, pitch_deg=6.6)
    gate = _gate()
    assert gate.ok is True
    assert "pose_borderline" not in (gate.warnings or [])
    assert WARNING_MESSAGES["pose_borderline"] not in (gate.warning_message or "")
    assert gate.metrics["ofiq_pose"]["pitch_deg"] == 6.6


@pytest.mark.usefixtures("_pose_gate_env")
def test_frontal_pose_passes_clean(monkeypatch):
    _mock_pose(monkeypatch, yaw_deg=1.2, pitch_deg=2.5)
    gate = _gate()
    assert gate.ok is True
    assert "pose_borderline" not in (gate.warnings or [])
    assert gate.metrics["ofiq_pose"]["yaw_deg"] == 1.2


@pytest.mark.usefixtures("_pose_gate_env")
def test_ofiq_none_passes_without_pose_metric(monkeypatch):
    _mock_pose(monkeypatch, yaw_deg=None, pitch_deg=None)
    gate = _gate()
    assert gate.ok is True
    assert "ofiq_pose" not in gate.metrics
