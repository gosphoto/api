"""After Gemini, keep the Gemini frame. Pose fallback must not restore pre-cutout."""

from __future__ import annotations

from unittest.mock import patch

import cv2
import numpy as np

from app import edit as edit_mod


def test_keep_gemini_when_yaw_pitch_worsens(monkeypatch):
    """Short/bald crown + worse pose still returns Gemini pixels."""
    monkeypatch.setattr(edit_mod.config, "EDIT_POSE_FALLBACK_DEG", 0.4)

    pre = np.full((40, 32, 3), 40, np.uint8)
    gem = np.full((40, 32, 3), 200, np.uint8)

    out, meta = edit_mod._maybe_pose_face_protect(pre, gem, prefer_pre_cutout=True)
    assert meta["applied"] is False
    assert meta["mode"] is None
    assert meta["reason"] == "keep_gemini"
    assert int(out[0, 0, 0]) == 200
    assert out is gem


def test_keep_gemini_for_tall_hair_when_pose_worsens(monkeypatch):
    monkeypatch.setattr(edit_mod.config, "EDIT_POSE_FALLBACK_DEG", 0.4)

    pre = np.full((40, 32, 3), 40, np.uint8)
    gem = np.full((40, 32, 3), 200, np.uint8)

    out, meta = edit_mod._maybe_pose_face_protect(pre, gem, prefer_pre_cutout=False)
    assert meta["applied"] is False
    assert meta["mode"] is None
    assert meta["reason"] == "keep_gemini"
    assert int(out[0, 0, 0]) == 200
    assert out is gem


def test_run_edit_riverflow_keeps_gemini_canvas_when_pose_worsens(monkeypatch):
    """Pre-cutout 900x1600 must not replace or squash the Gemini 864x1184 frame."""
    monkeypatch.setattr(edit_mod.config, "PRE_EDIT_REPLICATE_CUTOUT", False)
    monkeypatch.setattr(edit_mod.config, "EDIT_POSE_FALLBACK_DEG", 0.4)
    monkeypatch.setattr(edit_mod.config, "MAX_IMAGE_SIDE", 2000)

    src = np.full((80, 45, 3), 30, np.uint8)
    pre = np.full((80, 45, 3), 40, np.uint8)
    gemini = np.full((59, 43, 3), 210, np.uint8)
    gemini[10:40, 8:30] = (20, 20, 20)
    ok, gemini_buf = cv2.imencode(".jpg", gemini)
    assert ok
    orig_jpg = cv2.imencode(".jpg", src)[1].tobytes()

    monkeypatch.setattr(
        edit_mod,
        "_pre_edit_roll_deskew",
        lambda jpg: (
            orig_jpg,
            pre,
            {"applied": False, "roll_deg": 0.0, "reason": "test_stub"},
        ),
    )
    monkeypatch.setattr(
        edit_mod,
        "analyze_baldness",
        lambda _bgr: type("C", (), {"gap_ratio": 0.32, "as_dict": lambda self: {"gap_ratio": 0.32}})(),
    )

    with patch.object(edit_mod, "_decode_image", return_value=src):
        with patch.object(
            edit_mod,
            "assess_holey_hair_risk",
            return_value={"risk": False, "reason": "not_light_crown"},
        ):
            with patch.object(
                edit_mod, "edit_selfie_riverflow", return_value=gemini_buf.tobytes()
            ):
                out, meta = edit_mod.run_edit_riverflow(
                    orig_jpg,
                    mime="image/jpeg",
                    model="google/gemini-2.5-flash-image",
                )

    assert out.shape[:2] == (59, 43)
    assert meta["pose_fallback"]["applied"] is False
    assert meta["face_protected"] is False
    assert int(out[0, 0, 0]) >= 200


def test_roll_align_noop_without_landmarks(monkeypatch):
    from app import face_protect as fp

    monkeypatch.setattr(fp, "_landmarks_xy", lambda bgr: None)
    img = np.full((40, 32, 3), 90, np.uint8)
    out, roll = fp.roll_align_bgr(img)
    assert roll == 0.0
    assert out is img
