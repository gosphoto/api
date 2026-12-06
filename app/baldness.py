"""Crown silhouette for passport crop — no bald/short-hair steering.

Always ``is_bald=False``. Measured crown gap only hints ``crown_factor``.
Gray/silver hair stays in the subject mask so the crown line sits on hair,
not in empty white above the head.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from .gate import _landmarker

_LEFT_EYE = 33
_RIGHT_EYE = 263
_CHIN = 152
_FOREHEAD = 10

BALD_GAP_RATIO_MAX = 0.30  # kept for tests/docs; never sets is_bald
DEFAULT_CROWN_FACTOR = 0.45
MIN_CROWN_FACTOR = 0.14
MAX_CROWN_FACTOR = 0.65


@dataclass(frozen=True)
class BaldnessAnalysis:
    is_bald: bool
    confidence: float
    gap_ratio: float
    crown_factor: float
    source: str  # silhouette | heuristic | no_face

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def person_mask(
    bgr: np.ndarray,
    *,
    tol: int = 40,
    plate_tol: int = 8,
) -> np.ndarray:
    """Subject on white studio, including textured gray/silver hair."""
    px = bgr.astype(np.int16)
    deficit = (255 - px).max(axis=2)
    hard = deficit > tol

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (5, 5))
    mean_sq = cv2.blur(gray * gray, (5, 5))
    var = np.maximum(mean_sq - mean * mean, 0.0)

    b_ch, g_ch, r_ch = px[:, :, 0], px[:, :, 1], px[:, :, 2]
    chroma = np.maximum(np.maximum(r_ch, g_ch), b_ch) - np.minimum(
        np.minimum(r_ch, g_ch), b_ch
    )
    luma = 0.114 * b_ch + 0.587 * g_ch + 0.299 * r_ch

    light_hair = (
        (deficit > plate_tol)
        & (deficit <= tol)
        & (luma >= 160)
        & (chroma <= 40)
        & (var >= 8.0)
    )
    return hard | light_hair


def silhouette_top_y(
    bgr: np.ndarray,
    *,
    mid_x: float,
    half_width: float,
    tol: int = 40,
) -> float | None:
    """Topmost subject row in a vertical band around face midline."""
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
    """Measure crown gap for crop hint; never reports bald."""
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    result = _landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks:
        return BaldnessAnalysis(
            is_bald=False,
            confidence=0.0,
            gap_ratio=DEFAULT_CROWN_FACTOR,
            crown_factor=DEFAULT_CROWN_FACTOR,
            source="no_face",
        )

    lm = result.face_landmarks[0]
    forehead_y = lm[_FOREHEAD].y * h
    chin_y = lm[_CHIN].y * h
    face_span = max(chin_y - forehead_y, 1.0)
    mid_x = ((lm[_LEFT_EYE].x + lm[_RIGHT_EYE].x) / 2.0) * w
    sil_y = silhouette_top_y(
        bgr,
        mid_x=mid_x,
        half_width=max(face_span * 0.35, w * 0.08),
    )
    if sil_y is None or sil_y >= forehead_y:
        return BaldnessAnalysis(
            is_bald=False,
            confidence=0.2,
            gap_ratio=DEFAULT_CROWN_FACTOR,
            crown_factor=DEFAULT_CROWN_FACTOR,
            source="heuristic",
        )

    return classify_gap_ratio((forehead_y - sil_y) / face_span)


def estimate_crown_y(
    bgr: np.ndarray,
    lm: Any,
    *,
    crown_factor: float = DEFAULT_CROWN_FACTOR,
) -> tuple[float, BaldnessAnalysis | None]:
    """Prefer real silhouette crown; never mark bald."""
    h, w = bgr.shape[:2]
    forehead_y = lm[_FOREHEAD].y * h
    chin_y = lm[_CHIN].y * h
    face_span = max(chin_y - forehead_y, 1.0)
    mid_x = ((lm[_LEFT_EYE].x + lm[_RIGHT_EYE].x) / 2.0) * w
    sil_y = silhouette_top_y(
        bgr,
        mid_x=mid_x,
        half_width=max(face_span * 0.35, w * 0.08),
    )
    if sil_y is not None and sil_y < forehead_y:
        gap_ratio = (forehead_y - sil_y) / face_span
        return float(sil_y), classify_gap_ratio(gap_ratio)
    return forehead_y - float(crown_factor) * face_span, None
