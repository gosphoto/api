"""Detect light/low-chroma crowns that Gemini tends to eat into #FFFFFF holes."""

from __future__ import annotations

from typing import Any

import numpy as np

from .face_parse import CLASS_HAIR, parse_mask

# Crown band inside BiSeNet hair — exclude frame corners.
_CROWN_Y0_PCT = 5.0
_CROWN_Y1_PCT = 45.0
_CROWN_X0_FRAC = 0.12
_CROWN_X1_FRAC = 0.88

# Gray/silver/platinum hair on the crown (not wall speculars ~255).
_LIGHT_LUMA_MIN = 150.0
_LIGHT_LUMA_MAX = 230.0
_LIGHT_CHROMA_MAX = 40.0

_RISK_LIGHT_FRAC_MIN = 0.55
_RISK_LUMA50_MIN = 160.0
_RISK_LUMA50_MAX = 220.0
_RISK_CHROMA50_MAX = 35.0
_RISK_CROWN_PIX_MIN = 1500
_RISK_HAIR_PIX_MIN = 500


def assess_holey_hair_risk(bgr: np.ndarray) -> dict[str, Any]:
    """Score whether the input crown is a holey-hair risk on a white plate.

    Uses BiSeNet ``CLASS_HAIR`` in the upper hair band. Risk means mostly
    light, low-chroma strands (gray / silver / platinum) — the class Gemini
    often turns into moth-eaten white holes after cutout+#FFFFFF composite.
    """
    empty: dict[str, Any] = {
        "risk": False,
        "hair_pix": 0,
        "crown_pix": 0,
        "crown_light_frac": 0.0,
        "crown_luma50": 0.0,
        "crown_chroma50": 0.0,
        "reason": "empty",
    }
    if bgr is None or bgr.size == 0 or bgr.ndim != 3:
        return empty

    mask = parse_mask(bgr)
    hair = mask == CLASS_HAIR
    hair_pix = int(hair.sum())
    if hair_pix < _RISK_HAIR_PIX_MIN:
        return {
            **empty,
            "hair_pix": hair_pix,
            "reason": "too_little_hair",
        }

    ys = np.where(hair)[0]
    y0 = int(np.percentile(ys, _CROWN_Y0_PCT))
    y1 = int(np.percentile(ys, _CROWN_Y1_PCT))
    h, w = bgr.shape[:2]
    crown = np.zeros_like(hair)
    crown[y0 : y1 + 1, :] = hair[y0 : y1 + 1, :]
    crown[:, : int(w * _CROWN_X0_FRAC)] = False
    crown[:, int(w * _CROWN_X1_FRAC) :] = False
    crown_pix = int(crown.sum())
    if crown_pix < 200:
        return {
            **empty,
            "hair_pix": hair_pix,
            "crown_pix": crown_pix,
            "reason": "crown_too_small",
        }

    pix = bgr[crown].astype(np.float32)
    b_ch, g_ch, r_ch = pix[:, 0], pix[:, 1], pix[:, 2]
    luma = 0.114 * b_ch + 0.587 * g_ch + 0.299 * r_ch
    chroma = np.maximum(np.maximum(r_ch, g_ch), b_ch) - np.minimum(
        np.minimum(r_ch, g_ch), b_ch
    )
    light = (
        (luma >= _LIGHT_LUMA_MIN)
        & (luma <= _LIGHT_LUMA_MAX)
        & (chroma <= _LIGHT_CHROMA_MAX)
    )
    light_frac = float(light.mean())
    luma50 = float(np.median(luma))
    chroma50 = float(np.median(chroma))
    risk = (
        light_frac >= _RISK_LIGHT_FRAC_MIN
        and _RISK_LUMA50_MIN <= luma50 <= _RISK_LUMA50_MAX
        and chroma50 <= _RISK_CHROMA50_MAX
        and crown_pix >= _RISK_CROWN_PIX_MIN
    )
    return {
        "risk": bool(risk),
        "hair_pix": hair_pix,
        "crown_pix": crown_pix,
        "crown_light_frac": round(light_frac, 3),
        "crown_luma50": round(luma50, 1),
        "crown_chroma50": round(chroma50, 1),
        "reason": "light_crown" if risk else "not_light_crown",
    }


def is_holey_hair_risk(bgr: np.ndarray) -> bool:
    return bool(assess_holey_hair_risk(bgr)["risk"])
