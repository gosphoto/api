"""Gemini prompt follows the pre-edit hair detector verdict."""

from __future__ import annotations

from unittest.mock import patch

import cv2
import numpy as np

from app import edit as edit_mod


HIT_SCORES = {
    "reason": "ok",
    "bangs_on_brows": False,
    "hair_on_cheek": True,
    "side_strands": {
        "left": {"cheek": 0.2681, "brow": 0.0, "hit": True},
        "right": {"cheek": 0.0, "brow": 0.062, "hit": False},
    },
}

CLEAN_SCORES = {
    "reason": "ok",
    "bangs_on_brows": False,
    "hair_on_cheek": False,
    "side_strands": {
        "left": {"cheek": 0.01, "brow": 0.0, "hit": False},
        "right": {"cheek": 0.0, "brow": 0.0, "hit": False},
    },
}


def _stub_pose_path(monkeypatch) -> None:
    monkeypatch.setattr(
        edit_mod,
        "_pre_edit_roll_deskew",
        lambda jpg: (jpg, None, {"applied": False, "roll_deg": 0.0, "reason": "test_stub"}),
    )


def _jpeg(w: int = 32, h: int = 40, color=(30, 60, 90)) -> bytes:
    img = np.full((h, w, 3), color, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _run_with_scores(monkeypatch, hair_scores):
    _stub_pose_path(monkeypatch)
    monkeypatch.setattr(edit_mod.config, "PRE_EDIT_REPLICATE_CUTOUT", False)
    src = np.full((40, 32, 3), 80, np.uint8)
    gemini_out = np.full((40, 32, 3), 255, np.uint8)
    gemini_out[10:30, 10:22] = (40, 40, 40)
    ok, gemini_buf = cv2.imencode(".jpg", gemini_out)
    assert ok
    seen: dict = {}

    def fake_gemini(image_bytes: bytes, mime: str = "image/jpeg", **kwargs):
        seen["prompt"] = kwargs.get("prompt")
        return gemini_buf.tobytes()

    with patch.object(edit_mod, "_decode_image", return_value=src):
        with patch.object(edit_mod, "edit_selfie_riverflow", side_effect=fake_gemini):
            _out, meta = edit_mod.run_edit_riverflow(
                _jpeg(),
                mime="image/jpeg",
                model="google/gemini-2.5-flash-image",
                hair_scores=hair_scores,
            )
    return seen, meta


def test_edit_uses_clear_prompt_when_gate_hair_on_cheek(monkeypatch):
    seen, meta = _run_with_scores(monkeypatch, HIT_SCORES)
    prompt = seen.get("prompt") or ""
    assert prompt.startswith("HAIR CLEAR")
    assert "fully bare" in prompt.lower()
    assert "do not invent bangs" in prompt.lower() or "do not add bangs" in prompt.lower()
    assert meta["hair_prompt"]["hit"] is True
    assert meta["hair_prompt"]["applied"] is True
    assert meta["passes"] == 1


def test_edit_uses_clear_prompt_when_brow_covered_without_cheek_hit(monkeypatch):
    scores = {
        "reason": "ok",
        "bangs_on_brows": False,
        "hair_on_cheek": False,
        "side_strands": {
            "left": {"cheek": 0.0784, "brow": 0.2558, "hit": False},
            "right": {"cheek": 0.0171, "brow": 0.0402, "hit": False},
        },
    }
    seen, meta = _run_with_scores(monkeypatch, scores)
    prompt = seen.get("prompt") or ""
    assert prompt.startswith("HAIR CLEAR")
    assert "0.2558" not in prompt
    assert meta["hair_prompt"]["hit"] is True
    assert meta["hair_prompt"]["applied"] is True
    assert meta["passes"] == 1


def test_edit_keeps_base_prompt_when_hair_scores_clean(monkeypatch):
    seen, meta = _run_with_scores(monkeypatch, CLEAN_SCORES)
    assert "HAIR CLEAR" not in (seen.get("prompt") or "")
    assert meta["hair_prompt"]["hit"] is False
    assert meta["hair_prompt"]["applied"] is False
    assert meta["passes"] == 1


def test_edit_scores_pre_gemini_frame_when_gate_scores_missing(monkeypatch):
    _stub_pose_path(monkeypatch)
    monkeypatch.setattr(edit_mod.config, "PRE_EDIT_REPLICATE_CUTOUT", False)
    src = np.full((40, 32, 3), 80, np.uint8)
    gemini_out = np.full((40, 32, 3), 255, np.uint8)
    ok, gemini_buf = cv2.imencode(".jpg", gemini_out)
    assert ok
    seen: dict = {}

    def fake_gemini(image_bytes: bytes, mime: str = "image/jpeg", **kwargs):
        seen["prompt"] = kwargs.get("prompt")
        return gemini_buf.tobytes()

    with patch.object(edit_mod, "_decode_image", return_value=src):
        with patch.object(edit_mod, "score_hair_before_edit", return_value=HIT_SCORES):
            with patch.object(edit_mod, "edit_selfie_riverflow", side_effect=fake_gemini):
                _out, meta = edit_mod.run_edit_riverflow(
                    _jpeg(),
                    mime="image/jpeg",
                    model="google/gemini-2.5-flash-image",
                )

    assert "HAIR CLEAR" in (seen.get("prompt") or "")
    assert meta["hair_prompt"]["applied"] is True
