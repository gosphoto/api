"""Unit tests for upright orientation scoring (no image fixtures)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app import gate
from app.gate import _pose_score


def test_pose_score_penalizes_not_upright():
    upright = _pose_score(0.0, 0.0, 0.0, True, face_center_y=0.5)
    inverted = _pose_score(0.0, 0.0, 0.0, False, face_center_y=0.5)
    assert inverted == upright + 180.0


def test_pose_score_prefers_higher_face_when_mesh_lies():
    """Regression: both orients report upright=True; lower face_cy must win."""
    inverted_looks_ok = _pose_score(2.9, 0.6, 3.4, True, face_center_y=0.673)
    truly_upright = _pose_score(0.7, 2.0, 9.5, True, face_center_y=0.447)
    assert truly_upright < inverted_looks_ok


@pytest.mark.parametrize(
    "upright,inverted",
    [
        ((2.33, 2.53, 14.78, 0.455), (1.08, -2.29, 0.68, 0.637)),
        ((-0.32, -2.33, 15.84, 0.422), (-2.94, -2.07, -1.23, 0.643)),
    ],
)
@pytest.mark.parametrize("rotation", [0, 180, 90, 270])
def test_upright_despite_flatter_inverted_mesh(monkeypatch, upright, inverted, rotation):
    """Recorded yaw, pitch, roll and face center; no customer pixels needed."""
    image = np.zeros((32, 16, 3), dtype=np.uint8)
    image[:16] = 255
    ok, encoded = cv2.imencode(".png", np.rot90(image, -(rotation // 90)))
    assert ok

    def analyze(frame):
        if frame.shape[0] < frame.shape[1]:
            return 0, 0, 0, 0, 0, False, 0.5, 0, None
        yaw, pitch, roll, cy = upright if frame[0, 0, 0] else inverted
        return 1, yaw, pitch, roll, 100, True, cy, 0.3, None

    monkeypatch.setattr(gate, "_analyze_bgr", analyze)
    oriented, meta = gate.upright_image(encoded.tobytes())
    assert meta["rotation_deg"] == rotation
    assert meta["upright_roll"] == upright[2]
    assert gate._decode_image(oriented)[0, 0, 0] > 200
