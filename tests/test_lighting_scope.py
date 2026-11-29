"""Replay the prod lighting scope through OFIQ and check calibrated verdicts.

Scope lives OUTSIDE git (client photos): /var/lib/gosphoto/test-scopes/lighting
on the prod VPS, or any local copy via GOSPHOTO_LIGHTING_SCOPE. Skips in CI,
where the scope and the OFIQ models are unavailable.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import pytest

from app import config
from app import ofiq_quality

SCOPE = Path(
    os.getenv("GOSPHOTO_LIGHTING_SCOPE", "/var/lib/gosphoto/test-scopes/lighting")
)
LABELS = SCOPE / "labels.json"

pytestmark = pytest.mark.skipif(
    not LABELS.is_file(),
    reason="lighting scope not available (set GOSPHOTO_LIGHTING_SCOPE)",
)


def _load_labels() -> list[dict]:
    # parametrize runs at collection time: without the scope (CI) return []
    # instead of raising; pytestmark skips the (empty) test.
    if not LABELS.is_file():
        return []
    data = json.loads(LABELS.read_text(encoding="utf-8"))
    return data["photos"]


@pytest.mark.parametrize("entry", _load_labels(), ids=lambda e: e["file"])
def test_scope_photo_matches_expected_verdict(entry: dict):
    path = SCOPE / entry["file"]
    assert path.is_file(), f"missing scope photo {path}"
    bgr = cv2.imread(str(path))
    assert bgr is not None, f"cannot decode {path}"
    illum = ofiq_quality.illumination_scalar(bgr)
    assert illum is not None, f"no OFIQ signal for {entry['file']}"
    scalar = illum["scalar"]

    expected_gate = entry["expected_gate"]
    if expected_gate == "reject":
        assert scalar < config.GATE_ILLUM_SCALAR_REJECT, (
            f"{entry['file']}: scalar {scalar} should be rejected "
            f"(< {config.GATE_ILLUM_SCALAR_REJECT})"
        )
    elif expected_gate == "pass":
        assert scalar >= config.GATE_ILLUM_SCALAR_WARN, (
            f"{entry['file']}: scalar {scalar} should pass warning-free "
            f"(>= {config.GATE_ILLUM_SCALAR_WARN})"
        )

    expected_edit = entry["expected_edit"]
    if expected_edit == "fail":
        assert scalar < config.EDIT_ILLUM_SCALAR_MIN, (
            f"{entry['file']}: scalar {scalar} should fail post-edit "
            f"(< {config.EDIT_ILLUM_SCALAR_MIN})"
        )
    elif expected_edit == "pass":
        assert scalar >= config.EDIT_ILLUM_SCALAR_MIN, (
            f"{entry['file']}: scalar {scalar} should pass post-edit "
            f"(>= {config.EDIT_ILLUM_SCALAR_MIN})"
        )

    # The recorded calibration anchor must stay reproducible.
    if "scalar" in entry:
        assert abs(scalar - entry["scalar"]) <= 2.0, (
            f"{entry['file']}: scalar {scalar} drifted from anchor "
            f"{entry['scalar']}"
        )
