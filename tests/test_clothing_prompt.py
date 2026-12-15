"""Clothing options must land distinctly in the Gosuslugi edit prompt."""

from __future__ import annotations

import pytest

from app import clothing as clothing_mod
from app.openrouter import GOSUSLUGI_EDIT_PROMPT, build_gosuslugi_edit_prompt


CLOTHING_MARKERS = {
    "business_suit": (
        "business suit jacket with lapels",
        "plain white collared dress shirt",
        "Do not use a t-shirt, tank, hoodie, or sweater.",
    ),
    "shirt_blouse": (
        "collared dress shirt or blouse",
        "Do not use a crew-neck t-shirt, tank top, or undershirt.",
    ),
    "casual_neutral": (
        "smart-casual clothing",
        "Do not keep the original informal t-shirt.",
    ),
    "original": (
        "original clothing exactly as shown in the input",
        "Do not change the garment type or color.",
    ),
}


def test_base_prompt_has_no_hardcoded_suit():
    g = GOSUSLUGI_EDIT_PROMPT.lower()
    assert "business suit" not in g
    assert "blazer" not in g
    assert "розовая приличная майка" not in GOSUSLUGI_EDIT_PROMPT
    assert "religious clothing" not in g
    assert "headwear" in g or "hijab" in g


def test_clothing_option_keys_match_markers():
    assert set(CLOTHING_MARKERS) == set(clothing_mod.CLOTHING_OPTIONS)


@pytest.mark.parametrize("clothing", sorted(clothing_mod.CLOTHING_OPTIONS))
@pytest.mark.parametrize("color", sorted(clothing_mod.CLOTHING_COLORS))
def test_every_clothing_and_color_pair_builds_a_distinct_fragment(clothing, color):
    fragment = clothing_mod.clothing_prompt_fragment(clothing, color)
    for needle in CLOTHING_MARKERS[clothing]:
        assert needle in fragment, (clothing, color, needle, fragment)
    assert fragment.startswith("Clothing:")
    if clothing == "original":
        assert clothing_mod.CLOTHING_COLORS[color] not in fragment
    else:
        color_words = clothing_mod.CLOTHING_COLORS[color]
        assert color_words in fragment
        assert f"must be {color_words}" in fragment or color_words in fragment


@pytest.mark.parametrize(
    "clothing", sorted(k for k in clothing_mod.CLOTHING_OPTIONS if k != "original")
)
@pytest.mark.parametrize("color", sorted(clothing_mod.CLOTHING_COLORS))
def test_built_prompt_keeps_clothing_in_its_own_paragraph(clothing, color):
    prompt = build_gosuslugi_edit_prompt(clothing, color)
    assert prompt.startswith(GOSUSLUGI_EDIT_PROMPT)
    assert "\n\nClothing:" in prompt
    clothing_para = prompt.split("\n\n", 1)[1]
    assert clothing_para.startswith("Clothing:")
    for needle in CLOTHING_MARKERS[clothing]:
        assert needle in clothing_para, (clothing, color, needle)
    assert clothing_mod.CLOTHING_COLORS[color] in clothing_para


def test_original_clothing_omits_color_words():
    prompt = build_gosuslugi_edit_prompt("original", "navy")
    clothing_para = prompt.split("\n\n", 1)[1]
    assert "original clothing exactly as shown in the input" in clothing_para
    assert clothing_mod.CLOTHING_COLORS["navy"] not in clothing_para
