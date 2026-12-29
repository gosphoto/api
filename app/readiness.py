"""Cheap pure-white-frame check: crop-only when the studio plate is already clean.

CPU-only (OpenCV). Fail-closed: any doubt → full edit.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

# JPEG noise around a #FFFFFF plate is allowed; 238–245 / gray / cream is not.
PURE_WHITE_MIN = 250.0
PURE_WHITE_CHROMA_MAX = 6.0
PURE_WHITE_FRAC_MIN = 0.97
FRAME_BG_MIN_PIX = 200
BAND_FRAC = 0.06

# Kept for older imports / docs; unused by the pure-white detector.
CORNER_WHITE_MIN = 245.0
BORDER_WHITE_MIN = 238.0
BORDER_WHITE_FRAC_MIN = 0.75
BORDER_BG_MIN_PIX = 200
BG_LUMA_STD_MAX = 14.0
BG_CHROMA_MEAN_MAX = 10.0
SUBJECT_AREA_FRAC_MIN = 0.08
SUBJECT_AREA_FRAC_MAX = 0.92


@dataclass(frozen=True)
class ReadinessResult:
    ready: bool
    reason: str
    reasons: list[str] = field(default_factory=list)
    scores: dict[str, Any] = field(default_factory=dict)
    source: str = "cpu_pure_white"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _person_mask_near_white(bgr: np.ndarray, *, tol: int = 40) -> np.ndarray:
    """Subject ≈ not near-white (works after studio bg or pure white canvas)."""
    return (255 - bgr.astype(np.int16)).max(axis=2) > tol


def _white_frame_mask(h: int, w: int) -> np.ndarray:
    """Top band plus left/right bands down to the vertical midpoint."""
    band = max(6, int(BAND_FRAC * min(h, w)))
    frame = np.zeros((h, w), dtype=bool)
    frame[:band, :] = True
    mid = max(band, h // 2)
    frame[:mid, :band] = True
    frame[:mid, -band:] = True
    return frame


def _pure_white_mask(bgr: np.ndarray) -> np.ndarray:
    pix = bgr.astype(np.float32)
    luma = pix.mean(axis=2)
    chroma = np.linalg.norm(pix - luma[:, :, None], axis=2)
    return (np.min(pix, axis=2) >= PURE_WHITE_MIN) & (chroma <= PURE_WHITE_CHROMA_MAX)


def assess_readiness(bgr: np.ndarray) -> ReadinessResult:
    """Return ready=True only when the top/side frame background is pure white."""
    if bgr is None or bgr.size == 0 or bgr.ndim != 3:
        return ReadinessResult(
            ready=False,
            reason="empty",
            reasons=["empty"],
            scores={},
        )

    h, w = bgr.shape[:2]
    subject = _person_mask_near_white(bgr)
    frame = _white_frame_mask(h, w)
    n_bg = int(frame.sum())
    white = _pure_white_mask(bgr)
    pix = bgr.astype(np.float32)
    luma = pix.mean(axis=2)
    chroma = np.linalg.norm(pix - luma[:, :, None], axis=2)

    if n_bg < FRAME_BG_MIN_PIX:
        scores = {
            "frame_bg_pix": n_bg,
            "frame_white_frac": 0.0,
            "frame_luma_mean": 0.0,
            "frame_chroma_mean": 999.0,
            "frame_ok": False,
            "frame_sparse": True,
            "subject_area_frac": round(float(subject.mean()), 3),
        }
        return ReadinessResult(
            ready=False,
            reason="frame_sparse",
            reasons=["frame_sparse"],
            scores=scores,
        )

    # Score every frame pixel. Dark shadows must fail; they are not "subject".
    frac = float(white[frame].mean())
    luma_mean = float(luma[frame].mean())
    chroma_mean = float(chroma[frame].mean())
    frame_ok = (
        frac >= PURE_WHITE_FRAC_MIN
        and luma_mean >= PURE_WHITE_MIN
        and chroma_mean <= PURE_WHITE_CHROMA_MAX
    )
    scores: dict[str, Any] = {
        "frame_bg_pix": n_bg,
        "frame_white_frac": round(frac, 3),
        "frame_luma_mean": round(luma_mean, 1),
        "frame_chroma_mean": round(chroma_mean, 2),
        "frame_ok": frame_ok,
        "frame_sparse": False,
        "subject_area_frac": round(float(subject.mean()), 3),
        # Aliases so old pair readers still see a white-border score.
        "border_white_frac": round(frac, 3),
        "border_luma_mean": round(luma_mean, 1),
        "border_ok": frame_ok,
        "corner_white_ok": bool(np.all(bgr[:12, :12].mean(axis=(0, 1)) >= PURE_WHITE_MIN))
        and bool(np.all(bgr[:12, -12:].mean(axis=(0, 1)) >= PURE_WHITE_MIN)),
    }

    if not frame_ok:
        return ReadinessResult(
            ready=False,
            reason="frame_not_pure_white",
            reasons=["frame_not_pure_white"],
            scores=scores,
        )
    return ReadinessResult(
        ready=True,
        reason="studio_ready",
        reasons=[],
        scores=scores,
    )
