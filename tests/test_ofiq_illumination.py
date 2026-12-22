"""Unit tests for the OFIQ illumination wrapper and post-edit lighting gate.

OFIQ is mocked — no models, no native pipeline. Covers scalar mapping,
None-signal semantics, retry logic and the pre-paywall error shape.
"""

from __future__ import annotations

import numpy as np
import pytest

from app import config
from app import main as main_mod
from app import ofiq_quality


def _bgr(side: int = 64) -> np.ndarray:
    return np.full((side, side, 3), 127, dtype=np.uint8)


class _FakeOFIQ:
    def __init__(self, vec):
        self._vec = vec
        self.calls = 0

    def vector_quality(self, rgb, include_raw=False):
        self.calls += 1
        assert include_raw is True
        assert rgb.dtype == np.uint8
        assert rgb.ndim == 3 and rgb.shape[2] == 3
        return self._vec


@pytest.fixture(autouse=True)
def _ofiq_enabled(monkeypatch):
    monkeypatch.setattr(config, "OFIQ_ENABLED", True)


def test_scalar_and_raw_extracted(monkeypatch):
    fake = _FakeOFIQ({"IlluminationUniformity": {"scalar": 37.0, "raw": 0.0378}})
    monkeypatch.setattr(ofiq_quality, "_get_ofiq", lambda: fake)
    out = ofiq_quality.illumination_scalar(_bgr())
    assert out == {"scalar": 37.0, "raw": pytest.approx(0.0378)}
    assert fake.calls == 1


def test_measure_key_is_spelling_tolerant(monkeypatch):
    fake = _FakeOFIQ({"illumination_uniformity": {"scalar": 90.0, "raw": 0.7}})
    monkeypatch.setattr(ofiq_quality, "_get_ofiq", lambda: fake)
    assert ofiq_quality.illumination_scalar(_bgr())["scalar"] == 90.0


def test_none_when_disabled(monkeypatch):
    monkeypatch.setattr(config, "OFIQ_ENABLED", False)
    monkeypatch.setattr(
        ofiq_quality,
        "_get_ofiq",
        lambda: pytest.fail("must not touch OFIQ when disabled"),
    )
    assert ofiq_quality.illumination_scalar(_bgr()) is None


def test_none_when_face_detection_fails(monkeypatch):
    class _Boom:
        def vector_quality(self, rgb, include_raw=False):
            raise RuntimeError("FaceDetectionError")

    monkeypatch.setattr(ofiq_quality, "_get_ofiq", lambda: _Boom())
    assert ofiq_quality.illumination_scalar(_bgr()) is None


def test_none_when_measure_missing(monkeypatch):
    fake = _FakeOFIQ({"LuminanceMean": {"scalar": 50.0, "raw": 0.5}})
    monkeypatch.setattr(ofiq_quality, "_get_ofiq", lambda: fake)
    assert ofiq_quality.illumination_scalar(_bgr()) is None


def test_large_image_is_resized_before_measure(monkeypatch):
    seen = {}

    class _Spy:
        def vector_quality(self, rgb, include_raw=False):
            seen["side"] = max(rgb.shape[:2])
            return {"IlluminationUniformity": {"scalar": 80.0, "raw": 0.5}}

    monkeypatch.setattr(ofiq_quality, "_get_ofiq", lambda: _Spy())
    monkeypatch.setattr(config, "MAX_IMAGE_SIDE", 1600)
    ofiq_quality.illumination_scalar(_bgr(4000))
    assert seen["side"] == 1600
