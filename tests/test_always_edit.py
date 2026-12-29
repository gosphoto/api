"""Pure-white frames skip Gemini; other selfies still go through edit."""

from unittest.mock import MagicMock

import numpy as np

from app import main as main_mod
from app.readiness import ReadinessResult


def _patch_crop(monkeypatch, edited, cropped):
    monkeypatch.setattr(main_mod, "_decode_image", lambda _d: edited)
    monkeypatch.setattr(
        main_mod,
        "run_crop_stage",
        lambda *_a, **_k: (cropped, {"width": 40, "height": 50}, {"pass": True, "checks": {}}),
    )
    monkeypatch.setattr(main_mod, "encode_jpeg", lambda *_a, **_k: b"JPEG")
    monkeypatch.setattr(main_mod, "encode_pre_crop_jpeg", lambda *_a, **_k: b"PRECROP")
    monkeypatch.setattr(
        main_mod,
        "_print_payload",
        lambda *_a, **_k: (
            b"PRINT",
            {
                "width": 1,
                "height": 1,
                "dpi": 300,
                "copies": 4,
                "bytes": 1,
                "size_cm": [10, 15],
                "mime": "image/jpeg",
                "layout": "2x2",
            },
        ),
    )


def test_passport_stages_skip_edit_when_pure_white(monkeypatch):
    ready = ReadinessResult(ready=True, reason="studio_ready", scores={})
    edited = np.full((40, 32, 3), 255, np.uint8)
    cropped = np.full((50, 40, 3), 255, np.uint8)
    edit_calls = []
    skip_calls = []

    def fake_edit(data, mime="image/jpeg", **_kwargs):
        edit_calls.append((data, mime))
        return edited, {"cutout": "openrouter_edit", "model": "google/gemini-2.5-flash-image"}

    def fake_skip(data):
        skip_calls.append(data)
        return edited, {"cutout": "skip_edit", "skipped_gemini": True}

    _patch_crop(monkeypatch, edited, cropped)
    monkeypatch.setattr(main_mod, "assess_readiness", lambda _im: ready)
    monkeypatch.setattr(main_mod, "run_edit_stage", fake_edit)
    monkeypatch.setattr(main_mod, "prepare_skip_edit", fake_skip)

    out = main_mod._run_passport_stages(b"selfie", mime="image/jpeg")
    assert out["ok"] is True
    assert out["skipped_edit"] is True
    assert skip_calls == [b"selfie"]
    assert edit_calls == []
    assert out["edit_meta"]["cutout"] == "skip_edit"
    assert out["edit_stage_name"] == "skip_edit"


def test_passport_stages_edit_when_not_ready(monkeypatch):
    not_ready = ReadinessResult(ready=False, reason="frame_not_pure_white", scores={})
    edited = np.full((40, 32, 3), 255, np.uint8)
    cropped = np.full((50, 40, 3), 255, np.uint8)
    edit_calls = []

    def fake_edit(data, mime="image/jpeg", **_kwargs):
        edit_calls.append((data, mime))
        return edited, {"cutout": "openrouter_edit", "model": "google/gemini-2.5-flash-image"}

    _patch_crop(monkeypatch, edited, cropped)
    monkeypatch.setattr(main_mod, "assess_readiness", lambda _im: not_ready)
    monkeypatch.setattr(main_mod, "run_edit_stage", fake_edit)
    monkeypatch.setattr(main_mod, "prepare_skip_edit", MagicMock(side_effect=AssertionError("skip")))

    out = main_mod._run_passport_stages(b"selfie", mime="image/jpeg")
    assert out["ok"] is True
    assert out["skipped_edit"] is False
    assert edit_calls == [(b"selfie", "image/jpeg")]
    assert out["edit_meta"]["cutout"] == "openrouter_edit"


def test_preview_stages_skip_edit_when_pure_white(monkeypatch):
    ready = ReadinessResult(ready=True, reason="studio_ready", scores={})
    edited = np.full((40, 32, 3), 255, np.uint8)
    cropped = np.full((50, 40, 3), 255, np.uint8)
    preview_calls = []

    def fake_preview(*_a, **_k):
        preview_calls.append(True)
        return edited, {"cutout": "openrouter_edit"}

    _patch_crop(monkeypatch, edited, cropped)
    monkeypatch.setattr(main_mod, "assess_readiness", lambda _im: ready)
    monkeypatch.setattr(main_mod, "run_preview_edit", fake_preview)
    monkeypatch.setattr(
        main_mod,
        "prepare_skip_edit",
        lambda _d: (edited, {"cutout": "skip_edit", "skipped_gemini": True}),
    )
    monkeypatch.setattr(main_mod, "_preview_jpeg_from_bgr", lambda *_a, **_k: b"PREV")
    monkeypatch.setattr(main_mod, "make_preview_jpeg", lambda *_a, **_k: b"PREV")

    out = main_mod._run_preview_stages(b"selfie", mime="image/jpeg")
    assert out["ok"] is True
    assert out["skipped_edit"] is True
    assert out["edit_stage_name"] == "skip_edit"
    assert preview_calls == []


def test_preview_stages_edit_when_not_ready(monkeypatch):
    not_ready = ReadinessResult(ready=False, reason="frame_not_pure_white", scores={})
    edited = np.full((40, 32, 3), 255, np.uint8)
    cropped = np.full((50, 40, 3), 255, np.uint8)
    preview_calls = []

    def fake_preview(*_a, **_k):
        preview_calls.append(True)
        return edited, {"cutout": "openrouter_edit"}

    _patch_crop(monkeypatch, edited, cropped)
    monkeypatch.setattr(main_mod, "assess_readiness", lambda _im: not_ready)
    monkeypatch.setattr(main_mod, "run_preview_edit", fake_preview)
    monkeypatch.setattr(main_mod, "prepare_skip_edit", MagicMock(side_effect=AssertionError("skip")))
    monkeypatch.setattr(main_mod, "_preview_jpeg_from_bgr", lambda *_a, **_k: b"PREV")
    monkeypatch.setattr(main_mod, "make_preview_jpeg", lambda *_a, **_k: b"PREV")

    out = main_mod._run_preview_stages(b"selfie", mime="image/jpeg")
    assert out["ok"] is True
    assert out["skipped_edit"] is False
    assert preview_calls == [True]
