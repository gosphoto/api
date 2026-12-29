"""Upper↔lower face luminance uniformity (passport top/bottom fill).

OFIQ IlluminationUniformity only compares left/right cheek histograms.
Госуслуги also reject strong vertical gradients (overhead or under-monitor
light). This helper measures mean LAB L* in upper vs lower bands inside the
MediaPipe face bbox.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

# Fractions of face bbox height / width (plan: y 0.10–0.45 / 0.55–0.90, x 0.20–0.80).
_X0, _X1 = 0.20, 0.80
_UY0, _UY1 = 0.10, 0.45
_LY0, _LY1 = 0.55, 0.90
_MIN_BAND_PIX = 16


def _bbox_from_landmarks(
    landmarks, width: int, height: int
) -> tuple[int, int, int, int] | None:
    xs: list[float] = []
    ys: list[float] = []
    for lm in landmarks:
        try:
            xs.append(float(lm.x) * width)
            ys.append(float(lm.y) * height)
        except (AttributeError, TypeError, ValueError):
            continue
    if len(xs) < 3:
        return None
    x0, x1 = int(min(xs)), int(max(xs))
    y0, y1 = int(min(ys)), int(max(ys))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return x0, y0, x1, y1


def _band_mean_l(
    L: np.ndarray,
    *,
    x0: int,
    y0: int,
    fw: int,
    fh: int,
    y_frac0: float,
    y_frac1: float,
    exclude: np.ndarray | None = None,
) -> float | None:
    bx0 = x0 + int(fw * _X0)
    bx1 = x0 + int(fw * _X1)
    by0 = y0 + int(fh * y_frac0)
    by1 = y0 + int(fh * y_frac1)
    h, w = L.shape[:2]
    bx0, by0 = max(0, bx0), max(0, by0)
    bx1, by1 = min(w, bx1), min(h, by1)
    if by1 <= by0 or bx1 <= bx0:
        return None
    roi = L[by0:by1, bx0:bx1]
    if exclude is not None:
        if exclude.shape[:2] != L.shape[:2]:
            return None
        keep = ~exclude[by0:by1, bx0:bx1].astype(bool)
        if int(keep.sum()) < _MIN_BAND_PIX:
            return None
        return float(roi[keep].mean())
    if roi.size < _MIN_BAND_PIX:
        return None
    return float(roi.mean())


def vertical_illumination_delta(
    bgr: np.ndarray,
    landmarks: Any,
    exclude_mask: np.ndarray | None = None,
) -> dict[str, float] | None:
    """Return upper↔lower L* delta % or None when there is no signal.

    delta_pct = |upper − lower| / mean(upper, lower) × 100.
    exclude_mask: optional HxW beard/mustache mask; those pixels are left
    out of both bands. None: missing landmarks, tiny face, empty ROI, or
    too few pixels left after the mask — callers treat as no opinion
    (never hard-reject on None), except the beard recheck which keeps the
    original reject when the masked delta cannot be measured.
    """
    if landmarks is None or bgr is None or bgr.size == 0:
        return None
    h, w = bgr.shape[:2]
    box = _bbox_from_landmarks(landmarks, w, h)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    fw, fh = x1 - x0, y1 - y0
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    upper = _band_mean_l(
        L,
        x0=x0,
        y0=y0,
        fw=fw,
        fh=fh,
        y_frac0=_UY0,
        y_frac1=_UY1,
        exclude=exclude_mask,
    )
    lower = _band_mean_l(
        L,
        x0=x0,
        y0=y0,
        fw=fw,
        fh=fh,
        y_frac0=_LY0,
        y_frac1=_LY1,
        exclude=exclude_mask,
    )
    if upper is None or lower is None:
        return None
    mean = (upper + lower) / 2.0
    if mean <= 0:
        return None
    delta_pct = abs(upper - lower) / mean * 100.0
    return {
        "delta_pct": float(delta_pct),
        "upper_L": float(upper),
        "lower_L": float(lower),
    }
