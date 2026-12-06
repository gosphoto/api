"""Pose fallback: discard Gemini on short/bald crowns; keep Gemini for tall hair."""

from __future__ import annotations

import numpy as np

from app import edit as edit_mod


def test_pose_fallback_uses_pre_cutout_when_yaw_pitch_worsens(monkeypatch):
    """Short/bald crown + Gemini worsens pose → full pre-cutout."""
    monkeypatch.setattr(edit_mod.config, "EDIT_POSE_FALLBACK_DEG", 0.4)

    pre = np.full((40, 32, 3), 40, np.uint8)
    gem = np.full((40, 32, 3), 200, np.uint8)

    monkeypatch.setattr(
        edit_mod,
        "_pose_yaw_pitch",
        lambda bgr: (0.5, 1.0, 0.0) if bgr is pre else (1.2, 1.5, 0.0),
    )

    out, meta = edit_mod._maybe_pose_face_protect(pre, gem, prefer_pre_cutout=True)
    assert meta["applied"] is True
    assert meta["mode"] == "use_pre_cutout"
    assert meta["reason"] == "gemini_worsened_yaw_pitch"
    assert meta["prefer_pre_cutout"] is True
    assert meta["yaw_pitch_worsen"] == 1.2  # (1.2+1.5) - (0.5+1.0)
    assert int(out[0, 0, 0]) == 40  # pre pixels, not gemini
    assert out is not gem
    assert out is not pre  # copy so callers cannot mutate source


def test_pose_fallback_keeps_gemini_for_tall_hair_when_pose_worsens(monkeypatch):
    """Kitsan-like tall crown needs Gemini densify even if yaw/pitch worsen."""
    monkeypatch.setattr(edit_mod.config, "EDIT_POSE_FALLBACK_DEG", 0.4)

    pre = np.full((40, 32, 3), 40, np.uint8)
    gem = np.full((40, 32, 3), 200, np.uint8)

    monkeypatch.setattr(
        edit_mod,
        "_pose_yaw_pitch",
        lambda bgr: (0.5, 1.0, 0.0) if bgr is pre else (1.2, 1.5, 0.0),
    )

    out, meta = edit_mod._maybe_pose_face_protect(pre, gem, prefer_pre_cutout=False)
    assert meta["applied"] is False
    assert meta["mode"] is None
    assert meta["reason"] == "keep_gemini_hair"
    assert meta["prefer_pre_cutout"] is False
    assert int(out[0, 0, 0]) == 200
    assert out is gem


def test_pose_fallback_skips_when_gemini_pose_ok(monkeypatch):
    monkeypatch.setattr(edit_mod.config, "EDIT_POSE_FALLBACK_DEG", 0.4)

    pre = np.full((40, 32, 3), 40, np.uint8)
    gem = np.full((40, 32, 3), 200, np.uint8)

    monkeypatch.setattr(
        edit_mod,
        "_pose_yaw_pitch",
        lambda bgr: (0.9, 1.5, 0.0) if bgr is pre else (0.7, 1.4, 0.0),
    )

    out, meta = edit_mod._maybe_pose_face_protect(pre, gem, prefer_pre_cutout=True)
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
