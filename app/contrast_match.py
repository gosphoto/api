"""Restore face contrast that the edit stage flattened.

The Gemini edit often lowers local contrast on the face; the Gosuslugi editor
then flags the photo as "изменено в фоторедакторе". We compare the luminance
spread inside the face oval of the original upload and of the edited frame,
and lift the edited frame's contrast by the ratio (capped).
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageEnhance

from . import config
from .face_protect import _FACE_OVAL_IDX, _landmarks_xy

log = logging.getLogger("gosphoto-gate")

_MIN_OVAL_PIXELS = 500


def _face_luma_std(bgr: np.ndarray) -> float | None:
    """Std of LAB L channel inside the face oval; None when no face is found."""
    pts = _landmarks_xy(bgr)
    if pts is None:
        return None
    h, w = bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    poly = np.asarray(pts)[list(_FACE_OVAL_IDX)].astype(np.int32)
    cv2.fillPoly(mask, [poly], 255)
    inside = mask > 0
    if int(inside.sum()) < _MIN_OVAL_PIXELS:
        return None
    lum = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    return float(lum[inside].std())


def contrast_factor(std_in: float | None, std_out: float | None) -> float:
    """Pure decision rule: lift only when the edit clearly flattened the face."""
    if not std_in or not std_out or std_out <= 0:
        return 1.0
    ratio = std_in / std_out
    if ratio <= config.CONTRAST_MATCH_MIN_RATIO:
        return 1.0
    return float(min(ratio, config.CONTRAST_MATCH_MAX))


def match_face_contrast(
    edited_bgr: np.ndarray, original_bgr: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return (possibly contrast-lifted BGR, meta). Never raises."""
    meta: dict[str, Any] = {
        "enabled": bool(config.CONTRAST_MATCH_ENABLED),
        "factor": 1.0,
    }
    if not config.CONTRAST_MATCH_ENABLED:
        meta["reason"] = "disabled"
        return edited_bgr, meta
    try:
        std_in = _face_luma_std(original_bgr)
        std_out = _face_luma_std(edited_bgr)
    except Exception as e:  # landmarker/OpenCV failure must not break the pipeline
        log.warning("contrast_match: landmark/std failed: %s", e)
        meta["reason"] = "error"
        return edited_bgr, meta

    meta["std_in"] = round(std_in, 3) if std_in is not None else None
    meta["std_out"] = round(std_out, 3) if std_out is not None else None
    if std_in is None or std_out is None:
        meta["reason"] = "no_face"
        return edited_bgr, meta

    factor = contrast_factor(std_in, std_out)
    meta["factor"] = round(factor, 4)
    if factor <= 1.0:
        meta["reason"] = "not_flattened"
        return edited_bgr, meta

    rgb = cv2.cvtColor(edited_bgr, cv2.COLOR_BGR2RGB)
    lifted = ImageEnhance.Contrast(Image.fromarray(rgb)).enhance(factor)
    out = cv2.cvtColor(np.asarray(lifted, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    log.info(
        "contrast_match applied factor=%.3f std_in=%.2f std_out=%.2f",
        factor,
        std_in,
        std_out,
    )
    return out, meta
