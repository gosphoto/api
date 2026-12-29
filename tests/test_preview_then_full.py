"""Gemini preview before pay; CPU promote from edit_gemini after passport payment."""

from __future__ import annotations

import io
import time

from PIL import Image

from app import config
from app import full_render
from app import payments as payments_mod
from app import results


def _jpeg(size=(1000, 800), color=(180, 160, 140)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "RESULTS_ENABLED", True)
    monkeypatch.setattr(config, "PAIRS_DIR", tmp_path / "pairs")
    monkeypatch.setattr(config, "PAYMENTS_DIR", tmp_path / "payments")
    monkeypatch.setattr(config, "PAYMENTS_ENABLED", True)


def test_preview_edit_uses_gemini(monkeypatch):
    import pytest

    pytest.importorskip("mediapipe")
    from app import edit as edit_mod

    seen = {}

    def fake(
        image_bytes,
        mime="image/jpeg",
        *,
        model=None,
        prompt=None,
        reasoning=None,
        use_gosuslugi_scoring=None,
        **_kwargs,
    ):
        seen["model"] = model
        seen["reasoning"] = reasoning
        seen["prompt"] = prompt
        seen["bytes"] = image_bytes
        seen["use_gosuslugi_scoring"] = use_gosuslugi_scoring
        return _jpeg(size=(64, 80))

    monkeypatch.setattr(edit_mod, "edit_selfie_riverflow", fake)
    _bgr, meta = edit_mod.run_preview_edit(_jpeg(size=(1000, 800)))
    sent = Image.open(io.BytesIO(seen["bytes"]))
    assert max(sent.size) == 1000
    assert seen["model"] == config.RIVERFLOW_MODEL
    assert seen["model"] == "google/gemini-2.5-flash-image"
    assert seen["reasoning"] is None
    assert seen["use_gosuslugi_scoring"] is True
    assert isinstance(seen["prompt"], str) and "Clothing:" in seen["prompt"]
    assert meta["preview"] is True
    assert "riverflow" not in seen["model"]


def test_preview_payload_is_plain_gemini():
    from app.openrouter import build_generic_edit_images_payload

    payload = build_generic_edit_images_payload(
        b"fake",
        "image/jpeg",
        model="google/gemini-2.5-flash-image",
    )
    assert payload["model"] == "google/gemini-2.5-flash-image"
    assert "reasoning" not in payload
    assert "image_config" not in payload


def test_save_preview_does_not_write_full_jpeg(tmp_path, monkeypatch):
    _dirs(tmp_path, monkeypatch)
    rid = results.save_preview_result(
        _jpeg(size=(80, 100)),
        _jpeg(size=(120, 80)),
        meta={"source_pair": "20261002T120000Z_selfie", "doc_type": "passport_rf"},
    )
    assert rid
    folder = results.result_dir(rid)
    assert (folder / "preview_digital.jpg").is_file()
    assert (folder / "preview_print.jpg").is_file()
    assert not (folder / "digital.jpg").exists()
    assert not (folder / "print.jpg").exists()
    meta = results.load_meta(rid)
    assert meta["source_pair"] == "20261002T120000Z_selfie"
    assert meta.get("paid") is False
    cloned = results.clone_result(rid)
    assert results.load_meta(cloned)["source_pair"] == meta["source_pair"]


def test_full_render_starts_only_after_passport_payment(tmp_path, monkeypatch):
    _dirs(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "PAIRS_ENABLED", True)
    pair = tmp_path / "pairs" / "20261002T120000Z_selfie"
    pair.mkdir(parents=True)
    (pair / "in.jpg").write_bytes(_jpeg(size=(40, 50)))
    rid = results.save_preview_result(
        _jpeg(size=(40, 50)),
        _jpeg(size=(60, 40)),
        meta={"source_pair": "20261002T120000Z_selfie", "doc_type": "passport_rf"},
    )
    calls = []

    def fake_promote(result_id, meta):
        calls.append(result_id)
        return results.attach_paid_jpegs(
            result_id,
            _jpeg(size=(30, 40)),
            _jpeg(size=(50, 40)),
            mark_ready=False,
        )

    monkeypatch.setattr(full_render, "promote_paid_from_edit_gemini", fake_promote)
    full_render.ensure_started(rid)
    time.sleep(0.15)
    assert calls == []
    assert not (results.result_dir(rid) / "digital.jpg").exists()

    assert results.set_paid(
        rid, payment_id="pay-1", tochka_operation_id="op-1"
    )
    full_render.ensure_started(rid)
    deadline = time.time() + 3
    folder = results.result_dir(rid)
    while time.time() < deadline and not (
        calls and (folder / "digital.jpg").is_file() and (folder / "print.jpg").is_file()
    ):
        time.sleep(0.05)
    assert calls == [rid]
    meta = results.load_meta(rid)
    assert meta["full"]["status"] == "ready"
    assert "variants" not in meta or not meta.get("variants")
    assert not (folder / "digital_riverflow.jpg").exists()
    assert not (folder / "digital_gemini.jpg").exists()
    full_render.ensure_started(rid)
    time.sleep(0.15)
    assert calls == [rid]


def test_full_render_promotes_from_edit_gemini(tmp_path, monkeypatch):
    _dirs(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "PAIRS_ENABLED", True)
    pair = tmp_path / "pairs" / "20261002T130000Z_selfie"
    pair.mkdir(parents=True)
    (pair / "in.jpg").write_bytes(_jpeg(size=(40, 50)))
    (pair / "edit_gemini.jpg").write_bytes(
        _jpeg(size=(200, 260), color=(240, 240, 240))
    )
    rid = results.save_preview_result(
        _jpeg(size=(40, 50)),
        _jpeg(size=(60, 40)),
        meta={"source_pair": "20261002T130000Z_selfie", "doc_type": "passport_rf"},
    )
    results.set_paid(rid, payment_id="pay-g", tochka_operation_id="op-g")

    monkeypatch.setattr(
        full_render,
        "promote_paid_from_edit_gemini",
        lambda result_id, meta: results.attach_paid_jpegs(
            result_id,
            _jpeg(size=(30, 40), color=(100, 100, 100)),
            _jpeg(size=(50, 40), color=(90, 90, 90)),
            mark_ready=False,
        ),
    )
    full_render.ensure_started(rid)
    folder = results.result_dir(rid)
    deadline = time.time() + 3
    while time.time() < deadline and not (
        (folder / "digital.jpg").is_file()
        and (results.load_meta(rid) or {}).get("full", {}).get("status") == "ready"
    ):
        time.sleep(0.05)
    meta = results.load_meta(rid)
    assert meta["full"]["status"] == "ready"
    assert not meta.get("variants")
    assert (folder / "digital.jpg").is_file()
    assert (folder / "print.jpg").is_file()
    assert not (folder / "digital_riverflow.jpg").exists()
    assert not (folder / "digital_gemini.jpg").exists()


def test_paid_promote_reads_skip_or_input_without_gemini(tmp_path, monkeypatch):
    pair = tmp_path / "pair"
    pair.mkdir()
    (pair / "in.jpg").write_bytes(_jpeg(size=(40, 50), color=(250, 250, 250)))
    data, name = full_render._paid_precrop_bytes(pair)
    assert name == "in.jpg"
    assert data == (pair / "in.jpg").read_bytes()

    (pair / "edit_skip.jpg").write_bytes(_jpeg(size=(42, 52), color=(255, 255, 255)))
    data, name = full_render._paid_precrop_bytes(pair)
    assert name == "edit_skip.jpg"

    (pair / "edit_gemini.jpg").write_bytes(_jpeg(size=(44, 54), color=(240, 240, 240)))
    data, name = full_render._paid_precrop_bytes(pair)
    assert name == "edit_gemini.jpg"


def test_paid_promote_skip_without_gemini_writes_digital_and_print(tmp_path, monkeypatch):
    import numpy as np

    _dirs(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "PAIRS_ENABLED", True)
    pair = tmp_path / "pairs" / "20261229T140055Z_skip"
    pair.mkdir(parents=True)
    (pair / "in.jpg").write_bytes(_jpeg(size=(40, 50), color=(255, 255, 255)))
    (pair / "edit_skip.jpg").write_bytes(_jpeg(size=(80, 100), color=(255, 255, 255)))
    assert not (pair / "edit_gemini.jpg").exists()

    rid = results.save_preview_result(
        _jpeg(size=(40, 50)),
        _jpeg(size=(60, 40)),
        meta={
            "source_pair": "20261229T140055Z_skip",
            "doc_type": "passport_rf",
            "skipped_edit": True,
        },
    )
    results.set_paid(rid, payment_id="pay-skip", tochka_operation_id="op-skip")

    cropped = np.full((413, 331, 3), 255, np.uint8)

    monkeypatch.setattr(
        "app.crop.run_crop_stage",
        lambda *_a, **_k: (cropped, {"width": 331, "height": 413}, {"pass": True, "checks": {}}),
    )
    monkeypatch.setattr(
        "app.main._print_payload",
        lambda *_a, **_k: (
            _jpeg(size=(50, 40), color=(250, 250, 250)),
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

    assert full_render.promote_paid_from_edit_gemini(rid, results.load_meta(rid))
    folder = results.result_dir(rid)
    assert (folder / "digital.jpg").is_file()
    assert (folder / "print.jpg").is_file()
    assert not (pair / "edit_gemini.jpg").exists()


def test_resume_and_repeat_mark_paid_do_not_start_full(tmp_path, monkeypatch):
    _dirs(tmp_path, monkeypatch)
    rid = results.save_preview_result(
        _jpeg(size=(40, 50)),
        _jpeg(size=(60, 40)),
        meta={"resume_offer": True, "doc_type": "passport_rf"},
    )
    started = []
    monkeypatch.setattr(
        full_render, "ensure_started", lambda *args, **kwargs: started.append(args[0])
    )
    payments_mod._apply_unlock(
        {
            "product": "resume",
            "result_id": rid,
            "payment_id": "resume-pay",
        },
        tochka_operation_id="op-resume",
        paid_at="20261002T120000Z",
    )
    assert started == []

    payments_mod._apply_unlock(
        {
            "product": "passport",
            "result_id": rid,
            "payment_id": "passport-pay",
        },
        tochka_operation_id="op-passport",
        paid_at="20261002T120100Z",
    )
    assert started == [rid]

    record = {
        "payment_id": "already",
        "result_id": rid,
        "product": "passport",
        "status": "paid",
        "amount_kopecks": 30000,
    }
    payments_mod._write_payment(record)
    payments_mod.mark_paid("already", tochka_operation_id="op-again", source="test")
    assert started == [rid]


def test_email_waits_until_two_full_files(tmp_path, monkeypatch):
    _dirs(tmp_path, monkeypatch)
    rid = results.save_preview_result(
        _jpeg(size=(40, 50)),
        _jpeg(size=(60, 40)),
        meta={"doc_type": "passport_rf"},
    )
    results.set_paid(rid, payment_id="pay-2", tochka_operation_id="op-2")
    monkeypatch.setattr(
        full_render,
        "promote_paid_from_edit_gemini",
        lambda *_a, **_k: False,
    )
    status = full_render.wait_until_ready(rid, timeout_sec=2)
    assert status == "error"
    folder = results.result_dir(rid)
    assert not (folder / "digital.jpg").exists()
    assert not (folder / "print.jpg").exists()

    ready_id = results.save_result(
        _jpeg(size=(30, 40)),
        _jpeg(size=(50, 40)),
        meta={"doc_type": "passport_rf"},
    )
    results.set_paid(ready_id, payment_id="pay-3", tochka_operation_id="op-3")

    def boom(*_args, **_kwargs):
        raise AssertionError("full pipeline must not rerun a ready result")

    monkeypatch.setattr(full_render, "promote_paid_from_edit_gemini", boom)
    assert full_render.wait_until_ready(ready_id, timeout_sec=1) == "ready"
