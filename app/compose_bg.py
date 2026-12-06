"""Composite cutout images onto solid #FFFFFF."""

from __future__ import annotations

import cv2
import numpy as np


def decontaminate_alpha_colors(
    bgr_or_bgra: np.ndarray,
    *,
    radius: int = 2,
    soft_lo: float = 0.05,
    soft_hi: float = 0.98,
) -> np.ndarray:
    """Replace soft-edge RGB with nearby opaque foreground color.

    Classic cutout halo: semi-transparent hair pixels already contain a blend
    with the old (often white) backdrop. Sampling opaque neighbors recovers
    true hair color before compositing onto #FFFFFF (Photoshop-style
    Decontaminate / Remove White Matte intent).
    """
    if bgr_or_bgra.ndim != 3:
        raise ValueError("expected HWC image")
    if bgr_or_bgra.shape[2] == 3:
        return bgr_or_bgra.copy()
    if bgr_or_bgra.shape[2] != 4:
        raise ValueError(f"expected 3 or 4 channels, got {bgr_or_bgra.shape[2]}")

    out = bgr_or_bgra.copy()
    bgr = out[:, :, :3].astype(np.float32)
    a = out[:, :, 3].astype(np.float32) / 255.0
    opaque = a >= soft_hi
    soft = (a > soft_lo) & (a < soft_hi)
    if not soft.any() or not opaque.any():
        return out

    # Mean of opaque BGR in a local window (ignore non-opaque via mask).
    opaque_u8 = opaque.astype(np.uint8)
    k = 2 * max(1, int(radius)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    # Count of opaque neighbors (including self when opaque).
    count = cv2.filter2D(opaque_u8.astype(np.float32), -1, kernel.astype(np.float32))
    sum_bgr = np.stack(
        [
            cv2.filter2D(bgr[:, :, c] * opaque_u8, -1, kernel.astype(np.float32))
            for c in range(3)
        ],
        axis=2,
    )
    # Avoid div0; where no opaque neighbor, fall back to unpremultiply-vs-white.
    safe = np.maximum(count, 1.0)[:, :, None]
    neighbor = sum_bgr / safe
    has_neighbor = count >= 1.0

    white = 255.0
    a_safe = np.maximum(a, 1e-3)[:, :, None]
    unpremul = (bgr - white * (1.0 - a_safe)) / a_safe
    unpremul = np.clip(unpremul, 0.0, 255.0)

    replaced = np.where(has_neighbor[:, :, None], neighbor, unpremul)
    soft3 = soft[:, :, None]
    bgr = np.where(soft3, replaced, bgr)
    out[:, :, :3] = np.clip(bgr, 0, 255).astype(np.uint8)
    return out


def densify_light_hair_alpha(
    cutout_bgra: np.ndarray,
    original_bgr: np.ndarray,
    *,
    crown_frac: float = 0.38,
    alpha_hi: float = 0.55,
    opaque_hi: float = 0.85,
    densify_floor: float = 0.92,
    std_min: float = 4.0,
    near_radius: int = 5,
) -> np.ndarray:
    """Restore light/gray hair tips eaten by cutout using the original photo.

    In the crown band, where alpha is low but the original looks like hair
    (texture and/or adjacency to opaque hair), copy RGB from the original and
    raise alpha so Gemini does not see swiss-cheese on #FFFFFF.
    Flat wall pixels stay transparent. Shoulders / lower frame are untouched.
    """
    if cutout_bgra.ndim != 3 or cutout_bgra.shape[2] != 4:
        raise ValueError("cutout must be BGRA")
    if original_bgr.ndim != 3 or original_bgr.shape[2] != 3:
        raise ValueError("original must be BGR")

    h, w = cutout_bgra.shape[:2]
    if original_bgr.shape[:2] != (h, w):
        original_bgr = cv2.resize(
            original_bgr, (w, h), interpolation=cv2.INTER_LINEAR
        )

    out = cutout_bgra.copy()
    a = out[:, :, 3].astype(np.float32) / 255.0
    orig = original_bgr.astype(np.float32)
    gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    local_std = np.sqrt(np.maximum(cv2.blur((gray - blur) ** 2, (5, 5)), 0.0))

    crown_y = max(1, int(round(h * float(crown_frac))))
    crown = np.zeros((h, w), dtype=bool)
    crown[:crown_y, :] = True
    # Keep center mass of the head (ignore far corners of the frame).
    x0, x1 = int(w * 0.12), int(w * 0.88)
    crown[:, :x0] = False
    crown[:, x1:] = False

    opaque = a >= float(opaque_hi)
    near_k = 2 * max(1, int(near_radius)) + 1
    near_opaque = (
        cv2.dilate(
            opaque.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (near_k, near_k)),
        )
        > 0
    )

    # Cool/neutral or textured: hair tips, not flat cream wall (very low std).
    hair_like = (local_std >= float(std_min)) | near_opaque
    holes = crown & (a < float(alpha_hi)) & hair_like & near_opaque
    if not bool(holes.any()):
        return out

    # Mild close on the hole mask so tiny swiss-cheese islands fill.
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    holes_u8 = holes.astype(np.uint8) * 255
    holes_u8 = cv2.morphologyEx(holes_u8, cv2.MORPH_CLOSE, close_k)
    # Do not grow outside crown or far from opaque hair.
    holes = (holes_u8 > 0) & crown & near_opaque
    if not bool(holes.any()):
        return out

    out[holes, :3] = np.clip(orig[holes], 0, 255).astype(np.uint8)
    a2 = a.copy()
    a2[holes] = np.maximum(a2[holes], float(densify_floor))
    out[:, :, 3] = np.clip(np.round(a2 * 255.0), 0, 255).astype(np.uint8)
    return out


def composite_on_white(bgr_or_bgra: np.ndarray) -> np.ndarray:
    """Return BGR uint8 on white. Opaque 3-channel images pass through."""
    if bgr_or_bgra.ndim != 3:
        raise ValueError("expected HWC image")
    _h, _w, c = bgr_or_bgra.shape
    if c == 3:
        return bgr_or_bgra.copy()
    if c != 4:
        raise ValueError(f"expected 3 or 4 channels, got {c}")

    # OpenCV IMREAD_UNCHANGED: BGRA
    bgr = bgr_or_bgra[:, :, :3].astype(np.float32)
    a = bgr_or_bgra[:, :, 3].astype(np.float32) / 255.0
    white = np.full_like(bgr, 255.0)
    out = bgr * a[:, :, None] + white * (1.0 - a[:, :, None])
    return np.clip(out, 0, 255).astype(np.uint8)
