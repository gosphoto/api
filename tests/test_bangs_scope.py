"""Narrow bangs smoke scope: one brow-covering fringe + one clear brows."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from app.gate import prepare_upload, validate_image

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "bangs_scope"
WITH_BANGS = FIXTURES / "with_bangs_img4761.jpg"
NO_BANGS = FIXTURES / "no_bangs_bgsub.jpg"

BANGS_MESSAGE_SNIPPET = "чёлка закрывает брови"


def test_bangs_scope_fixtures_exist():
    assert WITH_BANGS.is_file(), WITH_BANGS
    assert NO_BANGS.is_file(), NO_BANGS


def test_no_bangs_bgsub_not_rejected_for_bangs():
    gate = validate_image(NO_BANGS.read_bytes())
    assert gate.reason != "bangs_on_brows"
    bangs = (gate.metrics or {}).get("bangs")
    if bangs is not None:
        assert bangs.get("bangs_on_brows") is False


def test_with_bangs_img4761_is_rejected():
    gate = validate_image(WITH_BANGS.read_bytes())
    assert gate.ok is False
    assert gate.reason == "bangs_on_brows"
    assert BANGS_MESSAGE_SNIPPET in gate.message
    bangs = (gate.metrics or {}).get("bangs") or {}
    assert bangs.get("bangs_on_brows") is True
    assert gate.bisenet_mask_png
    assert gate.bisenet_overlay_png


@pytest.mark.parametrize("photo,has_bangs", [(NO_BANGS, False), (WITH_BANGS, True)])
@pytest.mark.parametrize("rotation", [0, 180])
def test_prepare_upload_preserves_bangs_decision(photo, has_bangs, rotation):
    data = photo.read_bytes()
    if rotation:
        inverted = cv2.rotate(cv2.imread(str(photo)), cv2.ROTATE_180)
        ok, encoded = cv2.imencode(".png", inverted)
        assert ok
        data = encoded.tobytes()

    oriented, gate = prepare_upload(data)
    assert gate.metrics["rotation_deg"] == rotation
    if not rotation:
        assert oriented == data
    readiness = (gate.metrics or {}).get("readiness") or {}
    if readiness.get("ready"):
        assert "bangs" not in (gate.metrics or {})
        assert gate.bisenet_mask_png is None
        assert gate.reason != "bangs_on_brows"
        return
    assert gate.bisenet_mask_png
    assert gate.metrics["bangs"]["bangs_on_brows"] is has_bangs
    assert (gate.reason == "bangs_on_brows") is has_bangs
