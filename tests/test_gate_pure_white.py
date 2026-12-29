"""Pure-white frames skip BiSeNet in gate."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from app.gate import validate_image
from app.readiness import ReadinessResult


def _jpeg_bytes(bgr: np.ndarray) -> bytes:
    rgb = bgr[:, :, ::-1]
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def test_pure_white_gate_skips_bisenet(monkeypatch):
    pytest.importorskip("mediapipe")
    from app import gate as gate_mod

    called = {"bangs": 0}

    def boom(*_a, **_k):
        called["bangs"] += 1
        raise AssertionError("BiSeNet must not run on a pure-white frame")

    monkeypatch.setattr(
        gate_mod,
        "assess_readiness",
        lambda _im: ReadinessResult(ready=True, reason="studio_ready", scores={}),
    )
    monkeypatch.setattr(gate_mod.bangs_mod, "bangs_on_brows_score", boom)

    # Minimal non-face canvas: gate returns no_face before bangs anyway if no face.
    # Use a real fixture if present so landmarks exist.
    from pathlib import Path

    fixtures = Path(__file__).resolve().parent / "fixtures" / "bangs_gate" / "negative"
    photos = sorted(fixtures.glob("*.jpg"))
    assert photos, "need a negative bangs fixture"
    gate = validate_image(photos[0].read_bytes())
    assert called["bangs"] == 0
    assert "bangs" not in (gate.metrics or {})
    assert (gate.metrics or {}).get("readiness", {}).get("ready") is True
    assert gate.bisenet_overlay_png is None
    assert gate.bisenet_mask_png is None


def test_not_ready_gate_still_runs_bisenet(monkeypatch):
    pytest.importorskip("mediapipe")
    from app import gate as gate_mod

    called = {"bangs": 0}
    orig = gate_mod.bangs_mod.bangs_on_brows_score

    def wrapped(*_a, **_k):
        called["bangs"] += 1
        return orig(*_a, **_k)

    monkeypatch.setattr(
        gate_mod,
        "assess_readiness",
        lambda _im: ReadinessResult(ready=False, reason="frame_not_pure_white", scores={}),
    )
    monkeypatch.setattr(gate_mod.bangs_mod, "bangs_on_brows_score", wrapped)

    from pathlib import Path

    fixtures = Path(__file__).resolve().parent / "fixtures" / "bangs_gate" / "negative"
    photos = sorted(fixtures.glob("*.jpg"))
    assert photos, "need a negative bangs fixture"
    gate = validate_image(photos[0].read_bytes())
    assert called["bangs"] >= 1
    assert "bangs" in (gate.metrics or {})
    assert (gate.metrics or {}).get("readiness", {}).get("ready") is False
