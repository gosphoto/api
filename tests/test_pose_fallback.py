"""Pose fallback: discard Gemini when it worsens yaw/pitch (use pre-cutout)."""

from __future__ import annotations

import numpy as np

from app import edit as edit_mod


def test_pose_fallback_uses_pre_cutout_when_yaw_pitch_worsens(monkeypatch):
    """Gemini worsens pose → return full pre-cutout, not face_protect paste."""
    monkeypatch.setattr(edit_mod.config, "EDIT_POSE_FALLBACK_DEG", 0.4)

    pre = np.full((40, 32, 3), 40, np.uint8)
    gem = np.full((40, 32, 3), 200, np.uint8)

    monkeypatch.setattr(
        edit_mod,
        "_pose_yaw_pitch",
        lambda bgr: (0.5, 1.0, 0.0) if bgr is pre else (1.2, 1.5, 0.0),
    )

    out, meta = edit_mod._maybe_pose_face_protect(pre, gem)
    assert meta["applied"] is True
    assert meta["mode"] == "use_pre_cutout"
    assert meta["reason"] == "gemini_worsened_yaw_pitch"
    assert meta["yaw_pitch_worsen"] == 1.2  # (1.2+1.5) - (0.5+1.0)
    assert int(out[0, 0, 0]) == 40  # pre pixels, not gemini
    assert out is not gem
    assert out is not pre  # copy so callers cannot mutate source


def test_pose_fallback_skips_when_gemini_pose_ok(monkeypatch):
    monkeypatch.setattr(edit_mod.config, "EDIT_POSE_FALLBACK_DEG", 0.4)

    pre = np.full((40, 32, 3), 40, np.uint8)
    gem = np.full((40, 32, 3), 200, np.uint8)

    monkeypatch.setattr(
        edit_mod,
        "_pose_yaw_pitch",
        lambda bgr: (0.9, 1.5, 0.0) if bgr is pre else (0.7, 1.4, 0.0),
    )

    out, meta = edit_mod._maybe_pose_face_protect(pre, gem)
    assert meta["applied"] is False
    assert meta["reason"] == "pose_ok"
    assert meta["mode"] is None
    assert int(out[0, 0, 0]) == 200
    assert out is gem


def test_roll_align_noop_without_landmarks(monkeypatch):
    from app import face_protect as fp

    monkeypatch.setattr(fp, "_landmarks_xy", lambda bgr: None)
    img = np.full((40, 32, 3), 90, np.uint8)
    out, roll = fp.roll_align_bgr(img)
    assert roll == 0.0
    assert out is img
