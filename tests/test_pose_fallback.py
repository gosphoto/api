"""Pose fallback: restore pre-cutout face when Gemini worsens yaw/pitch."""

from __future__ import annotations

import numpy as np

from app import edit as edit_mod


def test_pose_fallback_applies_face_protect_when_yaw_pitch_worsens(monkeypatch):
    monkeypatch.setattr(edit_mod.config, "EDIT_POSE_FALLBACK_DEG", 0.4)

    pre = np.full((40, 32, 3), 40, np.uint8)
    gem = np.full((40, 32, 3), 200, np.uint8)
    protected = np.full((40, 32, 3), 77, np.uint8)

    monkeypatch.setattr(
        edit_mod,
        "_pose_yaw_pitch",
        lambda bgr: (0.5, 1.0, 0.0) if bgr is pre else (1.2, 1.5, 0.0),
    )
    monkeypatch.setattr(
        edit_mod,
        "apply_face_protect",
        lambda original, edited: (protected, True, {"applied": True, "align": "eyes"}),
    )

    out, meta = edit_mod._maybe_pose_face_protect(pre, gem)
    assert meta["applied"] is True
    assert meta["mode"] == "face_protect"
    assert meta["yaw_pitch_worsen"] == 1.2  # (1.2+1.5) - (0.5+1.0)
    assert int(out[0, 0, 0]) == 77


def test_pose_fallback_skips_when_gemini_pose_ok(monkeypatch):
    monkeypatch.setattr(edit_mod.config, "EDIT_POSE_FALLBACK_DEG", 0.4)

    pre = np.full((40, 32, 3), 40, np.uint8)
    gem = np.full((40, 32, 3), 200, np.uint8)
    called = {"n": 0}

    monkeypatch.setattr(
        edit_mod,
        "_pose_yaw_pitch",
        lambda bgr: (0.9, 1.5, 0.0) if bgr is pre else (0.7, 1.4, 0.0),
    )

    def boom(*_a, **_k):
        called["n"] += 1
        raise AssertionError("face_protect must not run")

    monkeypatch.setattr(edit_mod, "apply_face_protect", boom)
    out, meta = edit_mod._maybe_pose_face_protect(pre, gem)
    assert meta["applied"] is False
    assert meta["reason"] == "pose_ok"
    assert called["n"] == 0
    assert int(out[0, 0, 0]) == 200


def test_roll_align_noop_without_landmarks(monkeypatch):
    from app import face_protect as fp

    monkeypatch.setattr(fp, "_landmarks_xy", lambda bgr: None)
    img = np.full((40, 32, 3), 90, np.uint8)
    out, roll = fp.roll_align_bgr(img)
    assert roll == 0.0
    assert out is img
