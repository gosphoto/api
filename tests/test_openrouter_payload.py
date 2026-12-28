from app.openrouter import EDIT_PROMPT, build_edit_payload


def test_prompt_mentions_no_fringe():
    lower = EDIT_PROMPT.lower()
    assert "fringe" in lower or "spill" in lower or "halo" in lower


def test_prompt_forbids_skin_smoothing():
    lower = EDIT_PROMPT.lower()
    assert "smooth" in lower or "beauty" in lower
    assert "pore" in lower or "face" in lower


def test_prompt_allows_only_shoulders_and_bg():
    lower = EDIT_PROMPT.lower()
    assert "shoulder" in lower
    assert "forbidden" in lower
    assert "head" in lower
    assert "identity" in lower


def test_prompt_forbids_invented_jewelry():
    lower = EDIT_PROMPT.lower()
    assert "earring" in lower
    assert "nose ring" in lower or "piercing" in lower


def test_gosuslugi_prompt_is_resume_with_white_bg_no_skin_retouch():
    from app.openrouter import (
        GOSUSLUGI_EDIT_PROMPT,
        GOSUSLUGI_SCORING_PROMPT,
        GOSUSLUGI_SCORING_RUBRIC,
        RESUME_SUIT_PROMPT,
        build_gosuslugi_edit_prompt,
    )

    assert GOSUSLUGI_EDIT_PROMPT != RESUME_SUIT_PROMPT
    g = GOSUSLUGI_EDIT_PROMPT.lower()
    # Clothing is injected separately — base prompt must not hard-code a suit.
    assert "business suit" not in g
    assert "blazer" not in g
    assert "розовая приличная майка" not in GOSUSLUGI_EDIT_PROMPT
    assert "no age change" in g
    assert "#ffffff" in g
    assert "no blemish" in g
    assert "retouch" in g
    assert "retouch only local temporary blemishes" not in g
    assert "spot cleanup" not in g
    assert "head pose" in g or "frontal" in g
    assert "zero yaw" in g
    assert "both ears" in g
    assert "micro-yaw" in g or "do not turn" in g
    assert "correct any slanted" not in g
    assert "glare" in g or "reflection" in g
    assert "gray" in g or "grey" in g
    assert "overexpose" in g or "bleach" in g
    assert "soft studio lighting" not in g
    assert "even skin tone" not in g
    assert "lighting" in g
    assert "keep the input's own face lighting" in g
    assert "do not flatten" in g
    assert "passport" in g
    assert "harsh" in g or "one-sided" in g or "side light" in g or "rembrandt" in g
    assert "smile" in g
    assert "closed" in g and "lips" in g
    assert "corners" in g
    assert "teeth" in g
    assert "soft" in g or "polite" in g or "resting" in g
    assert "gosuslugi rejects" in g or "zero visible smile" in g
    assert "background:" in g
    assert "already" in g and "processed" in g and "upstream" in g
    assert "do not touch the background" in g
    assert "re-matte" not in g
    assert "re-cut" not in g
    assert "hair mass" in g
    assert "swiss-cheese" in g
    assert "do not tidy" in g
    assert "flyaway" not in g
    assert "wall halo" not in g
    s = GOSUSLUGI_SCORING_PROMPT.lower()
    assert "full hair silhouette" in s or "hair silhouette" in s
    assert "clothing must match" in s or "clothing:" in s
    assert not any(r.get("key") == "hair_integrity" for r in GOSUSLUGI_SCORING_RUBRIC)
    assert "face oval" in g
    assert "sweep" in g or "part" in g
    assert "do not tuck" in g
    assert "behind the ears" in g
    assert "invent" in g and "ear" in g
    assert "bangs" in g or "чёлка" in g
    assert "conditional" in g
    assert "if bangs" in g and "else" in g
    assert "sunglasses" in g
    assert "headwear" in g or "hat" in g or "hijab" in g
    assert "hijab" in g or "religious" in g
    built = build_gosuslugi_edit_prompt("business_suit", "navy")
    assert "Clothing:" in built
    assert "business suit jacket" in built
    assert "deep navy blue" in built
    assert "HAIR CLEAR" not in built


def test_hair_clear_prompt_only_when_detector_hit():
    from app.openrouter import build_gosuslugi_edit_prompt

    clean = {
        "reason": "ok",
        "bangs_on_brows": False,
        "hair_on_cheek": False,
        "side_strands": {
            "left": {"cheek": 0.01, "brow": 0.0, "hit": False},
            "right": {"cheek": 0.02, "brow": 0.0, "hit": False},
        },
    }
    hit = {
        "reason": "ok",
        "bangs_on_brows": False,
        "hair_on_cheek": True,
        "side_strands": {
            "left": {"cheek": 0.2681, "brow": 0.0, "hit": True},
            "right": {"cheek": 0.0, "brow": 0.062, "hit": False},
        },
    }
    failed = {"reason": "parse_error", "hair_on_cheek": True}

    clean_prompt = build_gosuslugi_edit_prompt("shirt_blouse", "navy", hair_scores=clean)
    hit_prompt = build_gosuslugi_edit_prompt("shirt_blouse", "navy", hair_scores=hit)
    failed_prompt = build_gosuslugi_edit_prompt(
        "shirt_blouse", "navy", hair_scores=failed
    )

    assert "HAIR CLEAR" not in clean_prompt
    assert "HAIR CLEAR" not in failed_prompt
    assert "HAIR CLEAR" in hit_prompt
    assert hit_prompt.startswith("HAIR CLEAR")
    assert "0.2681" not in hit_prompt
    assert "cheek=" not in hit_prompt
    lower = hit_prompt.lower()
    assert "farther" in lower or "further" in lower
    assert "fully bare" in lower
    assert "brow tail" in lower or "outer brow" in lower
    assert "cheekbones" in lower or "скул" in lower
    assert "small shift is not enough" in lower
    assert "do not invent bangs" in lower or "do not add bangs" in lower
    assert "parting" in lower
    assert "else" in lower
    assert "does not apply" in lower


def test_hair_clear_prompt_when_brow_is_covered_without_cheek_hit():
    from app.openrouter import build_gosuslugi_edit_prompt, hair_needs_clear

    covered_brow = {
        "reason": "ok",
        "bangs_on_brows": False,
        "hair_on_cheek": False,
        "side_strands": {
            "left": {"cheek": 0.0784, "brow": 0.2558, "hit": False},
            "right": {"cheek": 0.0171, "brow": 0.0402, "hit": False},
        },
    }
    light_brow_tip = {
        "reason": "ok",
        "bangs_on_brows": False,
        "hair_on_cheek": False,
        "side_strands": {
            "left": {"cheek": 0.0, "brow": 0.0, "hit": False},
            "right": {"cheek": 0.0, "brow": 0.062, "hit": False},
        },
    }

    assert hair_needs_clear(covered_brow) is True
    assert hair_needs_clear(light_brow_tip) is False
    prompt = build_gosuslugi_edit_prompt(
        "shirt_blouse", "navy", hair_scores=covered_brow
    )
    assert prompt.startswith("HAIR CLEAR")
    assert "0.2558" not in prompt
    assert "fully bare" in prompt.lower()


def test_gosuslugi_prompt_resume_and_edit_guards_remain():
    from app.openrouter import EDIT_PROMPT, GOSUSLUGI_EDIT_PROMPT, RESUME_SUIT_PROMPT

    g = GOSUSLUGI_EDIT_PROMPT.lower()
    r = RESUME_SUIT_PROMPT.lower()
    assert "religious clothing" in r
    assert "keep that clothing" in r
    assert "do not replace" in r
    assert "toy" in g or "foreign object" in g
    assert "mole" in g or "freckle" in g
    assert "invent" in g
    lower = EDIT_PROMPT.lower()
    assert "underexposed" in lower or "dark" in lower
    assert "beauty" in lower



def test_payload_uses_transparent_png_when_enabled(monkeypatch):
    monkeypatch.setattr("app.openrouter.config.OPENROUTER_IMAGE_MODEL", "openai/gpt-image-1")
    monkeypatch.setattr("app.openrouter.config.OPENROUTER_TRANSPARENT_BG", True)
    payload = build_edit_payload(b"fake", "image/jpeg")
    assert payload["model"] == "openai/gpt-image-1"
    assert payload["output_format"] == "png"
    assert payload["background"] == "transparent"
    assert payload["aspect_ratio"] == "2:3"
    assert payload["input_references"]


def test_payload_omits_transparent_when_disabled(monkeypatch):
    monkeypatch.setattr("app.openrouter.config.OPENROUTER_TRANSPARENT_BG", False)
    payload = build_edit_payload(b"fake", "image/jpeg")
    assert "background" not in payload
    assert payload["output_format"] == "jpeg"


def test_gemini_keeps_3_4_aspect(monkeypatch):
    monkeypatch.setattr(
        "app.openrouter.config.OPENROUTER_IMAGE_MODEL", "google/gemini-2.5-flash-image"
    )
    monkeypatch.setattr("app.openrouter.config.OPENROUTER_TRANSPARENT_BG", False)
    payload = build_edit_payload(b"fake", "image/jpeg")
    assert payload["aspect_ratio"] == "3:4"


def test_riverflow_payload_uses_passed_model():
    from app.openrouter import build_riverflow_images_payload

    payload = build_riverflow_images_payload(
        b"fake", "image/jpeg", model="sourceful/riverflow-v2.5-pro"
    )
    assert payload["model"] == "sourceful/riverflow-v2.5-pro"
    assert payload["image_config"]["background_mode"] == "solid"
