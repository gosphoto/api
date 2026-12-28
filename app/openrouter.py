"""OpenRouter Image API — Riverflow white-bg edit (+ legacy /images helper)."""

from __future__ import annotations

import base64
import logging
import re
from typing import Any

import httpx

from . import config
from .clothing import clothing_prompt_fragment, normalize_clothing

log = logging.getLogger("gosphoto-gate")

EDIT_PROMPT = (
    "STRICT edit scope for a Russian passport / Gosuslugi photo. "
    "ALLOWED only: (1) replace background with transparent alpha or pure #FFFFFF; "
    "(2) clean the shoulder/clothing outline BELOW the neck; "
    "(3) if the source is dark, underexposed, noisy or soft — mild exposure lift "
    "and light denoise on the face, not a beauty filter. "
    "FORBIDDEN: any change to the head — face identity, eyes, brows, nose, mouth, ears, "
    "skin color, pores, freckles, wrinkles, stubble, expression, makeup, hair style/color/volume. "
    "Do not redraw, beautify, morph, beauty-smooth, or re-age the face. "
    "Do not invent a new face. Keep identity 100%. "
    "If the source is already well-lit and sharp, do not relight or retouch the face. "
    "Jewelry/accessories only if present on the input — do not add earrings, "
    "nose rings, piercings, chains, or pendants. If the selfie has no earrings, "
    "keep bare ears with no earrings. "
    "Only shoulders, background, and this optional exposure rescue may differ. "
    "Remove colour spill / halo on clothes edges."
)

# Resume / LinkedIn-style portrait (separate SKU).
RESUME_SUIT_PROMPT = (
    "Professional resume / LinkedIn headshot from this selfie. "
    "If the person wears religious clothing or a religious head covering "
    "(hijab, khimar, tichel, turban, kippah, nun's veil, abaya, modest religious "
    "dress) with the full face oval clearly visible: KEEP that clothing and "
    "covering exactly — do NOT replace with a business suit, blazer, shirt, or tie. "
    "Otherwise dress the person in a stylish modern business suit "
    "(well-fitted blazer, dress shirt, subtle tie optional if it fits the look). "
    "Keep the skin exactly as on the input: pores and real texture — no plastic skin, "
    "no heavy beauty filter, "
    "no age change. "
    "CRITICAL: preserve exact face identity, age, hair style/color, expression, "
    "eye color, facial proportions from the input. "
    "Framing: upper body / shoulders visible, face centered, soft studio lighting, "
    "neutral light-gray or soft off-white seamless backdrop. "
    "No watermarks, text, logos, or frames. Photorealistic, high quality."
)

# Base passport edit prompt (clothing injected via build_gosuslugi_edit_prompt).
GOSUSLUGI_EDIT_PROMPT = (
    "Passport / Gosuslugi photo edit from this selfie. "
    "HEADWEAR: if the person wears a religious head covering "
    "(hijab, khimar, tichel, turban, kippah, nun's veil) and the full face oval "
    "is clearly visible: KEEP that covering — face oval must stay fully open "
    "(no niqab/burqa covering the face). "
    "No secular headwear, hats, caps, headbands, decorative scarves, or "
    "service/military uniforms. "
    "Lighting: keep the input's own face lighting, contrast and shading. Do not "
    "flatten the face, do not add a fill light, a new key light, or new shadows. "
    "Only remove harsh cast shadows or a strong side gradient that is clearly "
    "present on the input. Keep the natural light-to-shadow contrast of the face. "
    "No specular hotspots created by the edit. "
    "Keep natural skin tone and midtone brightness — do not bleach, overexpose, "
    "flash-relight, or wash out the skin; no high-key chalky white cheeks/forehead. "
    "Keep pores and real texture — no plastic skin, no heavy beauty filter, "
    "no age change, no blemish/acne/redness retouch or skin smoothing. "
    "FORBIDDEN skin marks: do not invent, add, densify, or scatter moles, freckles, "
    "birthmarks, age spots, or any new skin dots/patches that are not clearly "
    "visible on the source face; if the input has few or no freckles/moles, the "
    "output must match — zero invented spots. "
    "CRITICAL: preserve exact face identity, age, hair style/color, "
    "eye color, facial proportions from the input. "
    "HAIR MASS (HARD): keep the full hair silhouette exactly as on the input — "
    "same outline, length, volume, parting, and color. EXCEPTION: side strands "
    "that touch or lie on the face oval at the cheeks or jaw must be moved back "
    "off the face oval, into the hair mass or over the shoulders, so the face "
    "edge is clear hair-free skin/background on both sides. Do NOT tidy, comb, "
    "smooth, shrink, or clean up the outer hair edge. Do NOT paint, fill, or "
    "replace any hair pixels with #FFFFFF / background white — including light "
    "gray, silver, white, or blonde hair (no holes, gaps, or swiss-cheese in "
    "the crown). "
    "Gosuslugi / RF passport rules: face must match the person's age; face fully "
    "open — hair must NOT cover or touch eyes, brows, forehead, cheekbones, or "
    "the face oval. "
    "If hair lies on an eyebrow or on a cheekbone, or against the cheek of the "
    "face oval: MUST sweep that hair off the skin, back into the hair mass or over "
    "the shoulders, until both eyebrows and both cheekbones (скулы) are bare. "
    "Do not leave a face-framing curtain of hair on the cheeks. "
    "Do NOT tuck hair behind the ears. Do NOT invent, redraw, or uncover ears that "
    "are covered or unclear on the input — keep ear visibility exactly as on the "
    "source (hair over ears is fine if the face oval stays open). "
    "Gaze straight into the camera lens. "
    "EXPRESSION / SMILE (HARD — Gosuslugi rejects any smile): "
    "mouth fully closed, lips gently together in a straight relaxed line; "
    "lip corners level — do NOT raise, lift, or pull the corners up even slightly; "
    "no smile, soft smile, half-smile, smirk, laugh, teeth, open mouth, or grimace. "
    "A resting / polite / photo smile still fails — wipe it to dead-neutral. "
    "If the input shows any smile or raised corners: MUST relax the mouth to "
    "passport-neutral closed lips (identity unchanged — only expression). "
    "Final check: zero visible smile; lips closed; corners not up. "
    "HEAD POSE / FRONTAL (HARD — Gosuslugi rejects any turn): "
    "face must look straight into the camera with zero yaw, zero pitch, zero roll. "
    "Both ears equally visible (same amount of left and right ear cartilage); "
    "nose tip on the vertical midline between the eyes; both cheeks the same width; "
    "eyes level, shoulders perfectly level, spine vertical. "
    "Do NOT turn, twist, or tilt the head even slightly; do NOT invent micro-yaw. "
    "Preserve the exact head orientation from the input when it is already "
    "near-frontal — clothing and lighting may change, head pose must not. "
    "If the person wears eyeglasses in the input: keep the same glasses; remove "
    "all lens glare, reflections, hotspots and flash bounce; eyes must be fully "
    "visible through clear lenses; frames must not cover or hide the eyes; "
    "no sunglasses, no tinted lenses; do not invent glasses if the input has none. "
    "Subject alone in frame: no other people, no toys, no pacifiers, no foreign "
    "objects in hands or near the face (same rules for children as for adults). "
    "Framing: upper body / shoulders visible, face centered; "
    "keep the input's face lighting and contrast; no added fill, no flattening; "
    "no new harsh side light or cast shadows. "
    "BACKGROUND: already processed upstream (solid #FFFFFF cutout). "
    "Do not touch the background at all. "
    "BANGS / чёлка (CONDITIONAL): "
    "Hair that touches a brow is the same failure as a long fringe. "
    "IF bangs/fringe/forelocks, or any side, temple, or face-framing strand, "
    "cover or touch either eyebrow, eyelid, eye, or cheekbone — including the "
    "outer tail of the brow and the hair lying on the cheek: sweep that hair off "
    "the brow and off the cheekbone, back into the hair mass or over the shoulders. "
    "Aggressively shorten bangs — leave only a short fringe on the top ~1/3 of "
    "the forehead; lower forehead + BOTH eyebrows + BOTH eyes must be bare "
    "(reconstruct brows if hidden). Do not leave hair on brows or on the "
    "cheekbones. "
    "A strand lying on a brow or on a cheekbone is a failed photo. "
    "ELSE (no hair touches either eyebrow or either cheekbone, brows and eyes "
    "fully visible): "
    "do NOT change the bangs at all — no trim, no lift, no restyle. "
    "Override 'preserve hair style' ONLY in the IF branch (face-oval clear). "
    "Do not restyle the hair mass beyond clearing the face oval and this "
    "conditional bangs fix. Never tidy the outer crown/silhouette. "
    "Do not cut or shorten the main hair outside the bangs IF-branch; do not "
    "change hair color or overall volume elsewhere; do not invent an "
    "unrelated new hairstyle. "
    "Final check, every face: both eyebrows and both cheekbones are bare, no hair "
    "lying on the brows or on the cheeks. "
    "No watermarks, text, logos, or frames. Photorealistic, high quality."
)

_HAIR_SCORE_FAIL_REASONS = frozenset({"no_model", "parse_error"})
# Side-brow coverage at this level is a curtain on the brow, not a light tip touch.
_BROW_HAIR_CLEAR_MIN = 0.18


def _side_brow_covered(side: dict[str, Any] | None) -> bool:
    if not isinstance(side, dict):
        return False
    try:
        return float(side.get("brow") or 0.0) >= _BROW_HAIR_CLEAR_MIN
    except (TypeError, ValueError):
        return False


def hair_needs_clear(scores: dict[str, Any] | None) -> bool:
    """True when the pre-edit detector found hair on brows or cheekbones."""
    if not isinstance(scores, dict):
        return False
    if str(scores.get("reason") or "") in _HAIR_SCORE_FAIL_REASONS:
        return False
    if scores.get("bangs_on_brows") or scores.get("hair_on_cheek"):
        return True
    sides = scores.get("side_strands") or {}
    if not isinstance(sides, dict):
        return False
    for name in ("left", "right"):
        side = sides.get(name) or {}
        if bool(side.get("hit")) or _side_brow_covered(side):
            return True
    return False


def hair_clear_prompt_fragment(scores: dict[str, Any] | None) -> str:
    """Unconditional clear instruction for a photo the detector already flagged."""
    if not hair_needs_clear(scores):
        return ""
    return (
        "HAIR CLEAR (THIS PHOTO): hair is covering the eyebrows or cheekbones. "
        "MUST pull that hair farther back until both eyebrows and both cheekbones "
        "are fully bare. A small shift is not enough. "
        "The whole brow must be visible, including the outer brow tail. "
        "The temple and cheekbone must be visible skin, with a clear gap between "
        "the hair and the face oval. Do not leave hair on the brows, temples, "
        "cheeks, or face oval. "
        "HAIR MASS keep-the-silhouette and do-not-tuck-behind-the-ears do not "
        "block moving the strands that cover the brows, temples, or cheekbones — "
        "move those strands back into the hair mass or over the shoulders. "
        "Keep the same length, color, volume, parting, and hairline. "
        "Do not invent bangs, a fringe, or a new haircut. "
        "If the input has no bangs, the forehead must stay open. "
        "The ELSE / do-not-change-bangs branch does not apply to this photo."
    )


def build_gosuslugi_edit_prompt(
    clothing: str | None = None,
    clothing_color: str | None = None,
    hair_scores: dict[str, Any] | None = None,
) -> str:
    """Base Gosuslugi prompt + Clothing: fragment from the user's choice."""
    c, color = normalize_clothing(clothing, clothing_color)
    prompt = GOSUSLUGI_EDIT_PROMPT + "\n\n" + clothing_prompt_fragment(c, color)
    extra = hair_clear_prompt_fragment(hair_scores)
    if extra:
        prompt = extra + "\n\n" + prompt
    return prompt

POST_CROP_CLEANUP_PROMPT = (
    "EDIT ONLY BACKGROUND PIXELS. "
    "UNDER NO CIRCUMSTANCES change face geometry — "
    "ни в коем случае не меняй геометрию лица: "
    "do not shorten, widen, round, slim, stretch, warp, or reshape the face, "
    "jaw, cheeks, chin, eyes, nose, mouth, or facial proportions. "
    "Do not change geometry. Do not change the face. Do not change the hairstyle. "
    "Do not change the clothing. "
    "Check whether any gray or grey background remains behind the person. "
    "Especially control the background behind hair or braids — "
    "особенно контролируй фон за волосами или косичками. "
    "The entire background must be one uniform pure white #FFFFFF only. "
    "Remove only gray areas, shadows, seams, halos, and remnants of the previous "
    "background. Do not change the person: preserve the exact face, identity, "
    "skin, hair, ears, neck, clothing, shoulders, colors, proportions, sharpness, "
    "position, framing, and 35x45 crop. Do not retouch, redraw, relight, beautify, "
    "recolor, or add anything. Output the same photo with only the background "
    "cleaned to solid #FFFFFF."
)

GOSUSLUGI_SCORING_PROMPT = (
    "Prefer a pure #FFFFFF seamless backdrop (not gray); keep face identity and "
    "keep the input's face lighting and contrast (no added fill, no flattening; "
    "no harsh side shadows created by the edit) "
    "with natural skin exposure "
    "(no bleach/overexpose); exact hair color and full hair silhouette from "
    "input — do not tidy the outer edge or fill hair with white "
    "(keep gray/silver/blonde crown continuous); "
    "no invented moles/freckles; "
    "open face with no hair on the oval: HARD — no side strand may touch, cross, "
    "or lie on the cheek or jaw outline on either side; sweep such strands back "
    "onto the hair mass or over the shoulders (never invent ears; do not cover "
    "ears that are visible on the input); bangs/чёлка: "
    "if any hair covers or touches either brow or either cheekbone, including a "
    "side strand on the brow tail or a face-framing curtain on the cheek, sweep "
    "it off the skin until both eyebrows and both cheekbones are bare — otherwise "
    "leave bangs unchanged; "
    "HARD no-smile: closed lips in a straight line, corners level (not raised), "
    "no soft/polite/resting smile or teeth; gaze at camera; "
    "clothing must match the Clothing: instructions in the edit prompt; "
    "keep religious head covering when the face oval is open; "
    "HARD frontal head pose: zero yaw/pitch/roll, both ears equally visible, "
    "nose on midline, level shoulders — no micro-turn; if glasses present — zero lens glare, eyes fully "
    "visible under frames; no secular hats/uniforms "
    "(keep religious cover if face oval open); "
    "alone in frame, no toys/objects; keep pores/texture — no blemish "
    "retouch, plastic skin, or heavy beauty filter."
)

GOSUSLUGI_SCORING_RUBRIC: list[dict[str, Any]] = [
    {
        "key": "white_bg",
        "label": "Pure white background",
        "description": "Backdrop is solid #FFFFFF with no shadows, vignette, or room objects.",
        "weight": 0.3,
    },
    {
        "key": "identity",
        "label": "Identity fidelity",
        "description": "Same face, age, skin tone/exposure and texture, hair color/density as the input; no invented freckles/moles, no beautify; clothing matches the requested Clothing instructions.",
        "weight": 0.45,
    },
    {
        "key": "ear_edges",
        "label": "Clean ear edges",
        "description": "Ear cartilage preserved; no redrawn or invented ears.",
        "weight": 0.25,
    },
]

class OpenRouterError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, body: Any = None):
        super().__init__(message)
        self.status = status
        self.body = body


def _data_url(image_bytes: bytes, mime: str = "image/jpeg") -> str:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _aspect_ratio_for_model(model: str) -> str:
    """gpt-image-* accepts 1:1|3:2|2:3|auto — not 3:4 (causes HTTP 400)."""
    m = (model or "").lower()
    if "gpt-image" in m:
        return "2:3"
    return "3:4"


def _headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://gosphoto.ru",
        "X-Title": "Gosphoto",
    }


def build_edit_payload(
    image_bytes: bytes,
    mime: str = "image/jpeg",
    *,
    model: str | None = None,
    prompt: str | None = None,
) -> dict[str, Any]:
    transparent = bool(config.OPENROUTER_TRANSPARENT_BG)
    model = model or config.OPENROUTER_IMAGE_MODEL
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt or EDIT_PROMPT,
        "aspect_ratio": _aspect_ratio_for_model(model),
        "output_format": "png" if transparent else "jpeg",
        "input_references": [
            {
                "type": "image_url",
                "image_url": {"url": _data_url(image_bytes, mime)},
            }
        ],
    }
    if transparent:
        payload["background"] = "transparent"
    return payload


def _decode_b64_image(b64: str) -> bytes:
    if "," in b64 and b64.strip().startswith("data:"):
        b64 = b64.split(",", 1)[1]
    return base64.b64decode(b64)


def _extract_image_bytes_from_images_api(data: dict[str, Any]) -> bytes:
    items = data.get("data") or []
    if not items:
        raise OpenRouterError("OpenRouter returned no image", body=data)
    item = items[0]
    b64 = item.get("b64_json")
    if b64:
        return _decode_b64_image(b64)
    img_url = item.get("url")
    if img_url:
        with httpx.Client(timeout=60) as client:
            r = client.get(img_url)
            r.raise_for_status()
            return r.content
    raise OpenRouterError("OpenRouter image missing b64_json/url", body=item)


def _extract_image_bytes_from_chat(data: dict[str, Any]) -> bytes:
    """Parse chat/completions multimodal image response."""
    choices = data.get("choices") or []
    if not choices:
        raise OpenRouterError("OpenRouter chat returned no choices", body=data)
    msg = choices[0].get("message") or {}

    for img in msg.get("images") or []:
        url = (
            (img.get("image_url") or {}).get("url")
            if isinstance(img, dict)
            else None
        )
        if not url and isinstance(img, dict):
            url = img.get("url") or img.get("b64_json")
        if isinstance(url, str) and url:
            if url.startswith("data:") or re.fullmatch(r"[A-Za-z0-9+/=\s]+", url[:80]):
                try:
                    return _decode_b64_image(url)
                except Exception:
                    pass
            if url.startswith("http"):
                with httpx.Client(timeout=60) as client:
                    r = client.get(url)
                    r.raise_for_status()
                    return r.content

    content = msg.get("content")
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") in ("image_url", "output_image", "image"):
                url = (part.get("image_url") or part.get("image") or {}).get("url")
                if not url:
                    url = part.get("url") or part.get("b64_json")
                if isinstance(url, str) and url:
                    if url.startswith("http"):
                        with httpx.Client(timeout=60) as client:
                            r = client.get(url)
                            r.raise_for_status()
                            return r.content
                    return _decode_b64_image(url)
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                m = re.search(
                    r"data:image/[^;]+;base64,([A-Za-z0-9+/=\s]+)", part["text"]
                )
                if m:
                    return base64.b64decode(m.group(1))

    if isinstance(content, str) and "base64," in content:
        m = re.search(r"data:image/[^;]+;base64,([A-Za-z0-9+/=\s]+)", content)
        if m:
            return base64.b64decode(m.group(1))

    raise OpenRouterError("OpenRouter chat response missing image", body=data)


def _post_json(
    path: str,
    payload: dict[str, Any],
    *,
    timeout: float | None = None,
) -> dict[str, Any]:
    if not config.OPENROUTER_API_KEY:
        raise OpenRouterError("OPENROUTER_API_KEY is not configured")
    url = f"{config.OPENROUTER_BASE_URL.rstrip('/')}/{path.lstrip('/')}"
    with httpx.Client(timeout=timeout or config.OPENROUTER_TIMEOUT_SEC) as client:
        resp = client.post(url, json=payload, headers=_headers())
    if resp.status_code >= 400:
        try:
            err_body = resp.json()
        except Exception:
            err_body = resp.text[:500]
        log.error("OpenRouter error %s %s: %s", path, resp.status_code, err_body)
        raise OpenRouterError(
            f"OpenRouter request failed ({resp.status_code})",
            status=resp.status_code,
            body=err_body,
        )
    return resp.json()


def edit_selfie(
    image_bytes: bytes,
    mime: str = "image/jpeg",
    *,
    model: str | None = None,
    prompt: str | None = None,
) -> bytes:
    payload = build_edit_payload(image_bytes, mime, model=model, prompt=prompt)
    data = _post_json("images", payload)
    return _extract_image_bytes_from_images_api(data)


def _riverflow_image_config() -> dict[str, Any]:
    """Native Riverflow v2.5 background + scoring (OpenRouter image_config)."""
    bg_mode = config.RIVERFLOW_BG_MODE or "solid"
    if bg_mode not in ("solid", "transparent", "original"):
        bg_mode = "solid"
    cfg: dict[str, Any] = {
        "aspect_ratio": "3:4",
        "image_size": config.RIVERFLOW_IMAGE_SIZE or "1K",
        "background_mode": bg_mode,
        "scoring_prompt": GOSUSLUGI_SCORING_PROMPT,
        "scoring_rubric": GOSUSLUGI_SCORING_RUBRIC,
    }
    if bg_mode == "solid":
        hex_color = config.RIVERFLOW_BG_HEX or "#FFFFFF"
        if not re.fullmatch(r"#[0-9A-Fa-f]{6}", hex_color):
            hex_color = "#FFFFFF"
        cfg["background_hex_color"] = hex_color
    return cfg


def _is_riverflow_model(model: str | None = None) -> bool:
    return "riverflow" in (model or config.RIVERFLOW_MODEL or "").lower()


def build_riverflow_images_payload(
    image_bytes: bytes,
    mime: str = "image/jpeg",
    *,
    model: str | None = None,
    prompt: str | None = None,
    reasoning: str | None = None,
) -> dict[str, Any]:
    """POST /images payload for Riverflow (fallback path)."""
    model = model or config.RIVERFLOW_MODEL
    bg_mode = config.RIVERFLOW_BG_MODE or "solid"
    if bg_mode not in ("solid", "transparent", "original"):
        bg_mode = "solid"
    out_fmt = "png" if bg_mode == "transparent" else "jpeg"
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt or GOSUSLUGI_EDIT_PROMPT,
        "aspect_ratio": "3:4",
        "resolution": config.RIVERFLOW_IMAGE_SIZE or "1K",
        "output_format": out_fmt,
        "input_references": [
            {
                "type": "image_url",
                "image_url": {"url": _data_url(image_bytes, mime)},
            }
        ],
        "image_config": _riverflow_image_config(),
    }
    effort = (
        reasoning if reasoning is not None else (config.RIVERFLOW_REASONING or "medium")
    ).strip().lower()
    if effort and effort != "none":
        payload["reasoning"] = {"effort": effort}
    return payload


def build_generic_edit_images_payload(
    image_bytes: bytes,
    mime: str = "image/jpeg",
    *,
    model: str | None = None,
    prompt: str | None = None,
) -> dict[str, Any]:
    """POST /images for non-Riverflow editors (e.g. FLUX.2 Pro) — no image_config."""
    model = model or config.RIVERFLOW_MODEL
    return {
        "model": model,
        "prompt": prompt or GOSUSLUGI_EDIT_PROMPT,
        "aspect_ratio": _aspect_ratio_for_model(model),
        "output_format": "jpeg",
        "input_references": [
            {
                "type": "image_url",
                "image_url": {"url": _data_url(image_bytes, mime)},
            }
        ],
    }


def edit_selfie_riverflow(
    image_bytes: bytes,
    mime: str = "image/jpeg",
    *,
    model: str | None = None,
    prompt: str | None = None,
    reasoning: str | None = None,
    use_gosuslugi_scoring: bool | None = None,
) -> bytes:
    """Gosuslugi white-bg via OpenRouter /images.

    Riverflow models get native background_mode + scoring; other models
    (e.g. google/gemini-2.5-flash-image) use a plain edit payload.
    Passport pipeline passes use_gosuslugi_scoring=True so clothing-augmented
    prompts still get the scoring rubric (not only the bare base constant).
    """
    use_model = model or config.RIVERFLOW_MODEL
    use_prompt = prompt or GOSUSLUGI_EDIT_PROMPT
    if use_gosuslugi_scoring is None:
        use_gosuslugi_scoring = use_prompt == GOSUSLUGI_EDIT_PROMPT
    if _is_riverflow_model(use_model) and use_gosuslugi_scoring:
        payload = build_riverflow_images_payload(
            image_bytes,
            mime,
            model=use_model,
            prompt=use_prompt,
            reasoning=reasoning,
        )
    else:
        payload = build_generic_edit_images_payload(
            image_bytes, mime, model=use_model, prompt=use_prompt
        )
    data = _post_json(
        "images",
        payload,
        timeout=config.RIVERFLOW_TIMEOUT_SEC,
    )
    return _extract_image_bytes_from_images_api(data)


def edit_selfie_resume(
    image_bytes: bytes,
    mime: str = "image/jpeg",
) -> bytes:
    """Business-suit resume portrait via OpenRouter /images (no Gosuslugi scoring)."""
    payload = build_generic_edit_images_payload(
        image_bytes,
        mime,
        prompt=RESUME_SUIT_PROMPT,
    )
    data = _post_json(
        "images",
        payload,
        timeout=config.RIVERFLOW_TIMEOUT_SEC,
    )
    return _extract_image_bytes_from_images_api(data)
