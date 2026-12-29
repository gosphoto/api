"""Decode vufinder/sam3 prompt JSON without calling Replicate."""

from __future__ import annotations

import numpy as np

from app.replicate_sam3 import mask_from_prompt_json, mask_png_bytes


def test_nested_mask_and_score():
    mask = [[[0, 1], [1, 0]]]
    payload = {"masks": [mask], "scores": [0.91], "boxes": [[0, 0, 1, 1]]}
    out = mask_from_prompt_json(payload, 2, 2)
    assert out is not None
    assert out.shape == (2, 2)
    assert out.tolist() == [[False, True], [True, False]]


def test_low_score_is_ignored():
    payload = {"masks": [[[[1, 1], [1, 1]]]], "scores": [0.2]}
    assert mask_from_prompt_json(payload, 2, 2) is None


def test_empty_masks_return_none():
    assert mask_from_prompt_json({"masks": [], "scores": []}, 4, 4) is None


def test_mask_png_roundtrip():
    mask = np.zeros((3, 3), dtype=bool)
    mask[1, 1] = True
    blob = mask_png_bytes(mask)
    assert blob is not None
    assert blob[:8] == b"\x89PNG\r\n\x1a\n"
