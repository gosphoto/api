"""Holey-hair risk is scored for meta, but Gemini still runs."""

from __future__ import annotations

from unittest.mock import patch

import cv2
import numpy as np

from app import edit as edit_mod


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


def _png_rgba_cutout() -> bytes:
    img = np.zeros((40, 32, 4), np.uint8)
    img[8:32, 8:24, :3] = (20, 40, 60)
    img[8:32, 8:24, 3] = 255
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_holey_hair_still_calls_second_model(monkeypatch):
    _stub_pose_path(monkeypatch)
    monkeypatch.setattr(edit_mod.config, "PRE_EDIT_REPLICATE_CUTOUT", True)
    monkeypatch.setattr(edit_mod.config, "REPLICATE_API_TOKEN", "r8_test")

    src = np.full((40, 32, 3), 80, np.uint8)
    gemini_out = np.full((40, 32, 3), 255, np.uint8)
    gemini_out[10:30, 10:22] = (40, 40, 40)
    ok, gemini_buf = cv2.imencode(".jpg", gemini_out)
    assert ok

    def fake_remove(image_bytes: bytes, mime: str = "image/jpeg"):
        return _png_rgba_cutout(), {
            "applied": True,
            "ok": True,
            "model": "851-labs/background-remover",
            "prediction_id": "pred-holey",
        }

    holey_scores = {
        "risk": True,
        "hair_pix": 5000,
        "crown_pix": 2000,
        "crown_light_frac": 0.9,
        "crown_luma50": 190.0,
        "crown_chroma50": 15.0,
        "reason": "light_crown",
    }

    with patch.object(edit_mod, "_decode_image", return_value=src):
        with patch.object(edit_mod, "remove_background", side_effect=fake_remove):
            with patch.object(
                edit_mod, "assess_holey_hair_risk", return_value=holey_scores
            ):
                with patch.object(
                    edit_mod, "edit_selfie_riverflow", return_value=gemini_buf.tobytes()
                ) as gemini:
                    _out, meta = edit_mod.run_edit_riverflow(
                        _jpeg(),
                        mime="image/jpeg",
                        model="google/gemini-2.5-flash-image",
                    )

    gemini.assert_called_once()
    assert meta.get("skipped_second_model") is not True
    assert meta["cutout"] == "openrouter_edit"
    assert meta["holey_hair"]["risk"] is True
    assert meta["pre_cutout"]["ok"] is True
    assert isinstance(meta.get("_pre_cutout_jpeg"), (bytes, bytearray))


def test_non_holey_still_calls_second_model(monkeypatch):
    _stub_pose_path(monkeypatch)
    monkeypatch.setattr(edit_mod.config, "PRE_EDIT_REPLICATE_CUTOUT", True)
    monkeypatch.setattr(edit_mod.config, "REPLICATE_API_TOKEN", "r8_test")

    src = np.full((40, 32, 3), 80, np.uint8)
    gemini_out = np.full((40, 32, 3), 255, np.uint8)
    gemini_out[10:30, 10:22] = (40, 40, 40)
    ok, gemini_buf = cv2.imencode(".jpg", gemini_out)
    assert ok

    def fake_remove(image_bytes: bytes, mime: str = "image/jpeg"):
        return _png_rgba_cutout(), {
            "applied": True,
            "ok": True,
            "model": "851-labs/background-remover",
        }

    with patch.object(edit_mod, "_decode_image", return_value=src):
        with patch.object(edit_mod, "remove_background", side_effect=fake_remove):
            with patch.object(
                edit_mod,
                "assess_holey_hair_risk",
                return_value={"risk": False, "reason": "not_light_crown"},
            ):
                with patch.object(
                    edit_mod, "edit_selfie_riverflow", return_value=gemini_buf.tobytes()
                ) as gemini:
                    _out, meta = edit_mod.run_edit_riverflow(
                        _jpeg(),
                        mime="image/jpeg",
                        model="google/gemini-2.5-flash-image",
                    )

    gemini.assert_called_once()
    assert meta.get("skipped_second_model") is not True
    assert meta["cutout"] == "openrouter_edit"
