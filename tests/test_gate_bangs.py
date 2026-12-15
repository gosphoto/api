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
