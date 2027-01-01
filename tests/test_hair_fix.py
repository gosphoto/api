"""hair_fix lets a brow-covering fringe continue past the bangs reject."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app import main
from app.gate import GateResult, prepare_upload, validate_image

FIXTURE = (
    Path(__file__).resolve().parent / "fixtures" / "bangs_scope" / "with_bangs_img4761.jpg"
)


def test_bangs_still_rejected_without_allow():
    gate = validate_image(FIXTURE.read_bytes())
    assert gate.ok is False
    assert gate.reason == "bangs_on_brows"


def test_bangs_reject_keeps_ofiq_pitch(monkeypatch):
    from app import ofiq_quality

    monkeypatch.setattr(
        ofiq_quality,
        "quality_signals",
        lambda _bgr: {
            "head_pose": {
                "yaw_deg": 1.1,
                "yaw_scalar": 95.0,
                "pitch_deg": 8.4,
                "pitch_scalar": 90.0,
                "roll_deg": 0.2,
                "roll_scalar": 100.0,
            }
        },
    )
    gate = validate_image(FIXTURE.read_bytes())
    assert gate.ok is False
    assert gate.reason == "bangs_on_brows"
    assert gate.metrics["ofiq_pose"]["pitch_deg"] == 8.4


def test_allow_bangs_does_not_stop_on_bangs():
    gate = validate_image(FIXTURE.read_bytes(), allow_bangs=True)
    assert gate.reason != "bangs_on_brows"
    bangs = (gate.metrics or {}).get("bangs") or {}
    readiness = (gate.metrics or {}).get("readiness") or {}
    if readiness.get("ready"):
        assert "bangs" not in (gate.metrics or {})
        return
    assert bangs.get("bangs_on_brows") is True


def test_prepare_upload_allow_bangs_keeps_other_checks():
    _oriented, gate = prepare_upload(FIXTURE.read_bytes(), allow_bangs=True)
    assert gate.reason != "bangs_on_brows"


def test_process_without_hair_fix_rejects_bangs():
    client = TestClient(main.app)
    response = client.post(
        "/api/process",
        files={"file": ("bangs.jpg", FIXTURE.read_bytes(), "image/jpeg")},
        data={"doc_type": "passport_rf"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is False
    assert body["reason"] == "bangs_on_brows"


def test_process_hair_fix_passes_allow_bangs(monkeypatch):
    seen: dict = {}

    def fake_prepare(data, *, allow_bangs=False):
        seen["allow_bangs"] = allow_bangs
        if not allow_bangs:
            return data, GateResult(
                False,
                "bangs_on_brows",
                "чёлка",
                1,
                {"bangs": {"bangs_on_brows": True}},
            )
        return data, GateResult(
            True,
            None,
            "ok",
            1,
            {"bangs": {"bangs_on_brows": True}},
        )

    def fake_cache(*_args, **_kwargs):
        return "cached-hair-fix"

    monkeypatch.setattr(main, "prepare_upload", fake_prepare)
    monkeypatch.setattr(main, "process_cache_lookup", fake_cache)
    monkeypatch.setattr(
        main,
        "load_meta",
        lambda _rid: {"doc_type": "passport_rf", "paid": False},
    )
    monkeypatch.setattr(
        main,
        "_build_process_done_payload",
        lambda result_id, _meta, **_kwargs: {
            "ok": True,
            "result_id": result_id,
        },
    )
    monkeypatch.setattr(main, "save_rejected", lambda *_args, **_kwargs: None)

    client = TestClient(main.app)
    blocked = client.post(
        "/api/process",
        files={"file": ("bangs.jpg", b"not-an-image", "image/jpeg")},
        data={"doc_type": "passport_rf"},
    )
    assert blocked.json()["reason"] == "bangs_on_brows"
    assert seen["allow_bangs"] is False

    allowed = client.post(
        "/api/process",
        files={"file": ("bangs.jpg", b"not-an-image", "image/jpeg")},
        data={"doc_type": "passport_rf", "hair_fix": "1"},
    )
    assert allowed.status_code == 200
    assert allowed.json()["ok"] is True
    assert seen["allow_bangs"] is True


def test_hair_fix_does_not_skip_other_gate_failure(monkeypatch):
    def fake_prepare(data, *, allow_bangs=False):
        assert allow_bangs is True
        return data, GateResult(False, "blur", "Фото размыто", 1, {})

    monkeypatch.setattr(main, "prepare_upload", fake_prepare)
    monkeypatch.setattr(main, "save_rejected", lambda *_args, **_kwargs: None)

    client = TestClient(main.app)
    response = client.post(
        "/api/process",
        files={"file": ("bangs.jpg", b"not-an-image", "image/jpeg")},
        data={"doc_type": "passport_rf", "hair_fix": "1"},
    )
    body = response.json()
    assert body["ok"] is False
    assert body["reason"] == "blur"
