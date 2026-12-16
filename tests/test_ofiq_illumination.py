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


# --- post-edit retry gate (main._ensure_edit_lighting) ---------------------


@pytest.fixture
def _thresholds(monkeypatch):
    monkeypatch.setattr(config, "EDIT_ILLUM_SCALAR_MIN", 68.0)
    monkeypatch.setattr(config, "EDIT_VERT_ILLUM_MAX", 15.0)
    # Isolate OFIQ retry tests from MediaPipe vertical measure.
    monkeypatch.setattr(main_mod, "_vertical_meta_from_bgr", lambda bgr: None)


def _illum_seq(monkeypatch, values):
    seq = iter(values)
    monkeypatch.setattr(
        main_mod.ofiq_quality, "illumination_scalar", lambda bgr: next(seq)
    )


@pytest.mark.usefixtures("_thresholds")
def test_post_edit_pass_first_try(monkeypatch):
    _illum_seq(monkeypatch, [{"scalar": 80.0, "raw": 0.5}])
    edited, meta = main_mod._ensure_edit_lighting(
        _bgr(), {"stage": "edit"}, lambda: pytest.fail("no retry expected")
    )
    assert meta["ofiq_illumination"]["scalar"] == 80.0
    assert "lighting_retry" not in meta


@pytest.mark.usefixtures("_thresholds")
def test_post_edit_retry_success(monkeypatch):
    _illum_seq(
        monkeypatch,
        [{"scalar": 40.0, "raw": 0.04}, {"scalar": 75.0, "raw": 0.4}],
    )
    retried = _bgr(32)
    edited, meta = main_mod._ensure_edit_lighting(
        _bgr(), {"stage": "edit"}, lambda: (retried, {"stage": "edit"})
    )
    assert edited is retried
    assert meta["lighting_retry"] is True
    assert meta["ofiq_illumination"]["scalar"] == 75.0


@pytest.mark.usefixtures("_thresholds")
def test_post_edit_double_fail_raises(monkeypatch):
    _illum_seq(
        monkeypatch,
        [{"scalar": 40.0, "raw": 0.04}, {"scalar": 33.0, "raw": 0.024}],
    )
    with pytest.raises(main_mod._LightingReject) as exc:
        main_mod._ensure_edit_lighting(
            _bgr(), {"stage": "edit"}, lambda: (_bgr(), {"stage": "edit"})
        )
    assert exc.value.scalar == 33.0


@pytest.mark.usefixtures("_thresholds")
def test_post_edit_retry_provider_error_keeps_first(monkeypatch):
    _illum_seq(monkeypatch, [{"scalar": 40.0, "raw": 0.04}])

    def _boom():
        raise RuntimeError("provider down")

    first = _bgr()
    edited, meta = main_mod._ensure_edit_lighting(first, {"stage": "edit"}, _boom)
    assert edited is first
    assert "provider down" in meta["lighting_retry_error"]


@pytest.mark.usefixtures("_thresholds")
def test_post_edit_no_signal_never_blocks(monkeypatch):
    _illum_seq(monkeypatch, [None])
    edited, meta = main_mod._ensure_edit_lighting(
        _bgr(), {"stage": "edit"}, lambda: pytest.fail("no retry expected")
    )
    assert "ofiq_illumination" not in meta


def test_edit_lighting_error_shape(monkeypatch):
    saved = {}
    monkeypatch.setattr(
        main_mod, "save_rejected", lambda data, **kw: saved.update(kw)
    )
    body = main_mod._edit_lighting_error(
        b"jpeg", main_mod._LightingReject(33.0, 0.0237)
    )
    assert body["ok"] is False
    assert body["stage"] == "edit"
    assert body["reason"] == "uneven_lighting"
    assert "освещение" in body["message"]
    assert body["metrics"]["ofiq_illumination"]["scalar"] == 33.0
    assert saved["reason"] == "edit_uneven_lighting"
