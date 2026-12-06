"""Bald/short-hair cue — disabled for crop steering.

``analyze_baldness`` always returns a neutral default so crop never takes the
bald crown grid (false bald on gray/silver hair was zooming faces for
Gosuslugi). Silhouette helpers remain for unit tests.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

BALD_GAP_RATIO_MAX = 0.30
DEFAULT_CROWN_FACTOR = 0.45
MIN_CROWN_FACTOR = 0.14
MAX_CROWN_FACTOR = 0.65

_FOREHEAD = 10
_CHIN = 152


@dataclass(frozen=True)
class BaldnessAnalysis:
    is_bald: bool
    confidence: float
    gap_ratio: float
    crown_factor: float
    source: str  # disabled | silhouette | heuristic | no_face

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def person_mask(bgr: np.ndarray, *, tol: int = 40) -> np.ndarray:
    """True where pixel is not near-white (subject on passport bg)."""
    return (255 - bgr.astype(np.int16)).max(axis=2) > tol


def silhouette_top_y(
    bgr: np.ndarray,
    *,
    mid_x: float,
    half_width: float,
    tol: int = 40,
) -> float | None:
    """Topmost non-white row in a vertical band around face midline."""
    h, w = bgr.shape[:2]
    if h < 8 or w < 8:
        return None
    x0 = max(0, int(mid_x - half_width))
    x1 = min(w, int(mid_x + half_width) + 1)
    if x1 <= x0:
        return None
    mask = person_mask(bgr, tol=tol)
    band = mask[:, x0:x1]
    rows = np.flatnonzero(band.any(axis=1))
    if rows.size == 0:
        return None
    return float(rows[0])


def classify_gap_ratio(gap_ratio: float) -> BaldnessAnalysis:
    """Map crown gap → crop factor; bald flag always off."""
    g = float(np.clip(gap_ratio, MIN_CROWN_FACTOR, MAX_CROWN_FACTOR))
    return BaldnessAnalysis(
        is_bald=False,
        confidence=0.0,
        gap_ratio=round(float(gap_ratio), 3),
        crown_factor=round(g, 3),
        source="silhouette",
    )


def analyze_baldness(bgr: np.ndarray) -> BaldnessAnalysis:
    """Disabled: never steer passport crop with a bald crown grid."""
    del bgr
    return BaldnessAnalysis(
        is_bald=False,
        confidence=0.0,
        gap_ratio=DEFAULT_CROWN_FACTOR,
        crown_factor=DEFAULT_CROWN_FACTOR,
        source="disabled",
    )


def estimate_crown_y(
    bgr: np.ndarray,
    lm: Any,
    *,
    crown_factor: float = DEFAULT_CROWN_FACTOR,
) -> tuple[float, BaldnessAnalysis | None]:
    """Crown Y from landmarks only (no bald silhouette steering)."""
    h = bgr.shape[0]
    forehead_y = lm[_FOREHEAD].y * h
    chin_y = lm[_CHIN].y * h
    face_span = max(chin_y - forehead_y, 1.0)
    return forehead_y - float(crown_factor) * face_span, None
