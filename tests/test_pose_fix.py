"""Unit tests for conditional pre-edit head-pose leveling (fofr/expression-editor)."""

from io import BytesIO

import numpy as np
from PIL import Image


def _jpeg(color=(120, 130, 140), size=(64, 64)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _bgr(color=(140, 130, 120), size=(64, 64)) -> np.ndarray:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = color
    return arr


def test_pose_fix_skips_when_within_tolerance(monkeypatch):
    from app import config, edit, ofiq_quality, replicate_pose

    monkeypatch.setattr(config, "POSE_FIX_ENABLED", True)
    monkeypatch.setattr(config, "REPLICATE_API_TOKEN", "test-token")
    monkeypatch.setattr(
        ofiq_quality,
        "quality_signals",
        lambda _bgr: {"head_pose": {"pitch_deg": 3.2, "yaw_deg": -1.5}},
    )
    called = []
    monkeypatch.setattr(
        replicate_pose,
        "fix_head_pose",
        lambda *a, **kw: called.append((a, kw)),
    )

    orig = _jpeg()
    pre = _bgr()
    out_jpg, out_bgr, meta = edit._pre_edit_pose_fix(orig, pre)
    assert out_jpg == orig
    assert out_bgr is pre
    assert meta["applied"] is False
    assert meta["reason"] == "within_tolerance"
    assert called == []


def test_pose_fix_triggers_with_negated_pitch(monkeypatch):
    from app import config, edit, ofiq_quality, replicate_pose

    monkeypatch.setattr(config, "POSE_FIX_ENABLED", True)
    monkeypatch.setattr(config, "REPLICATE_API_TOKEN", "test-token")

    calls = {"ofiq": 0, "args": None}

    def fake_ofiq(_bgr):
        calls["ofiq"] += 1
        if calls["ofiq"] == 1:
            return {"head_pose": {"pitch_deg": 9.31, "yaw_deg": -0.86}}
        return {"head_pose": {"pitch_deg": 2.4, "yaw_deg": -1.1}}

    fixed_bytes = _jpeg(color=(200, 190, 180))

    def fake_fix(jpg, *, rotate_pitch=0.0, rotate_yaw=0.0, **kw):
        calls["args"] = (rotate_pitch, rotate_yaw)
        return fixed_bytes, {"ok": True, "rotate_pitch": rotate_pitch, "total_time": 2.5}

    monkeypatch.setattr(ofiq_quality, "quality_signals", fake_ofiq)
    monkeypatch.setattr(replicate_pose, "fix_head_pose", fake_fix)

    orig = _jpeg()
    out_jpg, out_bgr, meta = edit._pre_edit_pose_fix(orig, _bgr())
    assert out_jpg == fixed_bytes
    assert out_bgr is not None
    assert meta["applied"] is True
    assert abs(calls["args"][0] - (-9.31)) < 1e-6
    assert calls["args"][1] == 0.0
    assert meta["out_pitch_deg"] == 2.4


def test_pose_fix_fails_open_on_replicate_error(monkeypatch):
    from app import config, edit, ofiq_quality, replicate_pose

    monkeypatch.setattr(config, "POSE_FIX_ENABLED", True)
    monkeypatch.setattr(config, "REPLICATE_API_TOKEN", "test-token")
    monkeypatch.setattr(
        ofiq_quality,
        "quality_signals",
        lambda _bgr: {"head_pose": {"pitch_deg": 8.5, "yaw_deg": 0.0}},
    )

    def boom(*a, **kw):
        raise replicate_pose.ReplicatePoseError("timeout")

    monkeypatch.setattr(replicate_pose, "fix_head_pose", boom)

    orig = _jpeg()
    pre = _bgr()
    out_jpg, out_bgr, meta = edit._pre_edit_pose_fix(orig, pre)
    assert out_jpg == orig
    assert out_bgr is pre
    assert meta["applied"] is False
    assert "timeout" in meta["reason"]


def test_replicate_pose_clamp():
    from app.replicate_pose import _clamp

    assert _clamp(-18.0, 12.0) == -12.0
    assert _clamp(15.0, 12.0) == 12.0
    assert _clamp(-7.5, 12.0) == -7.5
