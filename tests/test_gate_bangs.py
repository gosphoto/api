"""Hard-reject uploads where bangs cover the eyebrows (Gosuslugi face oval)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app import bangs as bangs_mod
from app import face_parse
from app.gate import validate_image

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "bangs_gate"
POSITIVE = sorted((FIXTURES / "positive").glob("*.jpg"))
NEGATIVE = sorted((FIXTURES / "negative").glob("*.jpg"))

BANGS_MESSAGE_SNIPPET = "чёлка закрывает брови"


def test_bangs_fixture_counts():
    assert len(POSITIVE) >= 30, f"need ≥30 positive fixtures, got {len(POSITIVE)}"
    assert len(NEGATIVE) >= 30, f"need ≥30 negative fixtures, got {len(NEGATIVE)}"
    assert (FIXTURES / "positive" / "semenova.jpg").is_file()


@pytest.mark.parametrize("path", POSITIVE, ids=lambda p: p.name)
def test_bangs_on_brows_photos_are_rejected(path: Path):
    gate = validate_image(path.read_bytes())
    readiness = (gate.metrics or {}).get("readiness") or {}
    if readiness.get("ready"):
        # Pure-white frames skip BiSeNet, so bangs are not gated on this path.
        assert gate.reason != "bangs_on_brows"
        assert "bangs" not in (gate.metrics or {})
        assert gate.bisenet_overlay_png is None
        assert gate.bisenet_mask_png is None
        return
    assert gate.ok is False
    assert gate.reason == "bangs_on_brows"
    assert BANGS_MESSAGE_SNIPPET in gate.message
    bangs = (gate.metrics or {}).get("bangs") or {}
    assert bangs.get("bangs_on_brows") is True


@pytest.mark.parametrize("path", NEGATIVE, ids=lambda p: p.name)
def test_no_bangs_photos_are_not_rejected_for_bangs(path: Path):
    gate = validate_image(path.read_bytes())
    assert gate.reason not in ("bangs_on_brows", "hair_on_cheek")
    bangs = (gate.metrics or {}).get("bangs")
    if bangs is not None:
        assert bangs.get("bangs_on_brows") is False


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize(
    "cheek_width,brow_side,expected",
    [
        (0, "same", False),  # hair only touches the brow tip
        (5, "opposite", False),  # never combine evidence from opposite sides
        (5, "same", True),  # partial brow and cheek on the same side
        (9, None, True),  # substantial cheek coverage alone
    ],
)
def test_side_strand_coverage(monkeypatch, mirror, cheek_width, brow_side, expected):
    # Synthetic symmetric cheek and brow regions. No user images or model needed.
    mask = np.full((100, 121), face_parse.CLASS_SKIN, np.uint8)
    h, w = mask.shape
    landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(468)]
    for corners, x, y in [
        (((127, 234), (93, 132), (205, 98), (133, 33)), 10, 40),
        (((356, 454), (323, 361), (425, 327), (362, 263)), 70, 40),
        (((70, 63), (105, 66), (107, 55), (65, 52, 53, 46)), 10, 20),
        (((300, 293), (334, 296), (336, 285), (295, 282, 283, 276)), 70, 20),
    ]:
        for indices, (dx, dy) in zip(corners, [(0, 0), (0, 10), (40, 10), (40, 0)]):
            for index in indices:
                landmarks[index] = SimpleNamespace(x=(x + dx) / w, y=(y + dy) / h)

    mask[40:51, : 10 + cheek_width] = face_parse.CLASS_HAIR
    if brow_side:
        x = 10 if brow_side == "same" else 108
        mask[20:31, x : x + 3] = face_parse.CLASS_HAIR
    if mirror:
        mask = np.fliplr(mask).copy()
    monkeypatch.setattr(
        face_parse,
        "parse_with_artifacts",
        lambda _: {"mask": mask, "mask_png": b"mask", "overlay_png": b"overlay"},
    )
    scores = bangs_mod.bangs_on_brows_score(np.zeros((h, w, 3), np.uint8), landmarks)
    assert scores["hair_on_cheek"] is expected
    assert scores["side_strands"]["right" if mirror else "left"]["hit"] is expected


def test_fallback_ignores_background_hat_above_clean_forehead():
    # When BiSeNet misses eyes (eye_n == 0) and mislabels background above the
    # head as hat (class 18), fallback must stay bounded to the skin bbox.
    mask = np.zeros((200, 120), np.uint8)
    mask[:80, :] = 18  # background pillow/wall mislabeled as hat
    mask[80:90, 35:85] = face_parse.CLASS_HAIR  # hair on crown above forehead
    mask[90:170, 35:85] = face_parse.CLASS_SKIN  # clean forehead + face

    scores = bangs_mod.hair_oval_intersection(mask)
    assert scores["eye_pix"] == 0
    assert scores["fallback"] < scores["thresh_fallback"]
    assert scores["bangs_on_brows"] is False

    # Adding actual bangs overlapping the upper skin bbox must still reject.
    mask[90:125, 40:80] = face_parse.CLASS_HAIR
    scores_with_bangs = bangs_mod.hair_oval_intersection(mask)
    assert scores_with_bangs["bangs_on_brows"] is True


def test_small_face_in_wide_frame_is_cropped_before_bisenet(monkeypatch):
    # Wide 1600x1066 frame with a small centered face (~20% of frame) must be
    # cropped around landmarks before BiSeNet so eyes/brows parse accurately.
    h, w = 1066, 1600
    landmarks = [SimpleNamespace(x=0.5, y=0.45) for _ in range(468)]
    landmarks[0] = SimpleNamespace(x=0.42, y=0.33)
    landmarks[1] = SimpleNamespace(x=0.58, y=0.57)

    seen_shapes: list[tuple[int, int]] = []

    def fake_parse(crop_bgr):
        seen_shapes.append(crop_bgr.shape[:2])
        ch, cw = crop_bgr.shape[:2]
        return {
            "mask": np.full((ch, cw), face_parse.CLASS_SKIN, np.uint8),
            "mask_png": b"mask",
            "overlay_png": b"overlay",
        }

    monkeypatch.setattr(face_parse, "parse_with_artifacts", fake_parse)
    scores = bangs_mod.bangs_on_brows_score(np.zeros((h, w, 3), np.uint8), landmarks)
    assert len(seen_shapes) == 1
    ch, cw = seen_shapes[0]
    assert ch < h and cw < w
    assert abs(ch - cw) <= 2
    assert scores["bangs_on_brows"] is False


def test_skin_lr_illumination_measures_cheek_asymmetry():
    h, w = 200, 200
    mask = np.full((h, w), face_parse.CLASS_SKIN, np.uint8)
    landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(468)]
    landmarks[0] = SimpleNamespace(x=0.2, y=0.1)
    landmarks[1] = SimpleNamespace(x=0.8, y=0.9)
    landmarks[168] = SimpleNamespace(x=0.5, y=0.45)

    even = np.full((h, w, 3), 160, np.uint8)
    res_even = bangs_mod._skin_lr_illumination(even, mask, landmarks)
    assert res_even is not None
    assert res_even["delta_pct"] == 0.0

    uneven = np.full((h, w, 3), 180, np.uint8)
    uneven[:, :100] = 90
    res_uneven = bangs_mod._skin_lr_illumination(uneven, mask, landmarks)
    assert res_uneven is not None
    assert res_uneven["delta_pct"] >= 30.0



