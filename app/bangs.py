"""Detect bangs and side strands covering the brows, eyes or cheekbones."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from . import config
from . import face_parse as fp

# Calibrated on bangs_gate overlays (hair|hat as fringe).
# Light brow tip-touch must PASS; only clear cover → reject.
DEFAULT_MID_MIN = 0.30
DEFAULT_FALLBACK_MIN = 0.35
DEFAULT_SKIN_TOUCH_MIN = 0.28
DEFAULT_BROW_TOUCH_MIN = 0.33
DEFAULT_BROWS_MISSING_MID_MIN = 0.25
DEFAULT_BROW_DILATE_PX = 10
DEFAULT_SKIN_DILATE_PX = 6

# MediaPipe polygons, paired by image side. Stay above the jaw and beard.
_CHEEK_AND_BROW = {
    "left": (
        (127, 234, 93, 132, 205, 98, 133, 33),
        (70, 63, 105, 66, 107, 55, 65, 52, 53, 46),
    ),
    "right": (
        (356, 454, 323, 361, 425, 327, 362, 263),
        (300, 293, 334, 296, 336, 285, 295, 282, 283, 276),
    ),
}


def _hair_fraction(mask: np.ndarray, polygon: np.ndarray) -> float:
    """Measure hair inside the expected feature, not beside its visible edge."""
    h, w = mask.shape
    x, y, width, height = cv2.boundingRect(polygon)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + width), min(h, y + height)
    if x1 <= x0 or y1 <= y0 or cv2.contourArea(polygon) < 8:
        return 0.0
    region = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(region, [polygon], 1, offset=(-x0, -y0))
    pixels = mask[y0:y1, x0:x1][region != 0]
    if pixels.size < 8:
        return 0.0
    return float(np.mean(pixels == fp.CLASS_HAIR))


def _side_strands(mask: np.ndarray, landmarks) -> dict[str, dict[str, Any]]:
    if landmarks is None or len(landmarks) < 468:
        return {}
    h, w = mask.shape
    points = np.array([(lm.x * w, lm.y * h) for lm in landmarks])
    if not np.isfinite(points).all():
        return {}
    points = np.rint(points).astype(np.int32)
    sides = {}
    for side, (cheek_ids, brow_ids) in _CHEEK_AND_BROW.items():
        cheek = _hair_fraction(mask, points[list(cheek_ids)])
        brow = _hair_fraction(mask, points[list(brow_ids)])
        # A light brow-tip touch alone is OK. A strand crossing both features
        # on the same side is stronger evidence than a cheek-edge touch.
        hit = cheek >= config.CHEEK_HAIR_MIN or (
            cheek >= config.SIDE_STRAND_CHEEK_MIN
            and brow >= config.SIDE_STRAND_BROW_MIN
        )
        sides[side] = {"cheek": round(cheek, 4), "brow": round(brow, 4), "hit": hit}
    return sides


def _dilate(binary: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return binary.astype(bool)
    k = 2 * int(radius) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(binary.astype(np.uint8), kernel, iterations=1).astype(bool)


def _part_mask(mask: np.ndarray, ids: int | tuple[int, ...]) -> np.ndarray:
    if isinstance(ids, tuple):
        out = np.zeros(mask.shape[:2], dtype=bool)
        for i in ids:
            out |= mask == i
        return out
    return mask == ids


def hair_oval_intersection(
    mask: np.ndarray,
    *,
    mid_min: float | None = None,
    fallback_min: float | None = None,
    skin_touch_min: float | None = None,
    brow_touch_min: float | None = None,
) -> dict[str, Any]:
    """Score fringe (hair|hat) covering brows/eyes on a BiSeNet class mask.

    Classes are mutually exclusive, so we measure:
    - mid: fringe in a band just above the eyes (center)
    - brow_touch: fringe inside dilated brow neighborhood
    - skin_touch: fringe along upper skin (forehead) boundary
    - fallback: upper-center fringe when eyes are barely parsed
    - brows_missing: eyes present but brows nearly gone (covered)
    """
    if mask is None or mask.size == 0:
        return {
            "hit": False,
            "bangs_on_brows": False,
            "ratio": 0.0,
            "frac": 0.0,
            "reason": "empty_mask",
        }

    t_mid = float(
        mid_min
        if mid_min is not None
        else getattr(config, "BANGS_MID_MIN", DEFAULT_MID_MIN)
    )
    t_fb = float(
        fallback_min
        if fallback_min is not None
        else getattr(config, "BANGS_FALLBACK_MIN", DEFAULT_FALLBACK_MIN)
    )
    t_st = float(
        skin_touch_min
        if skin_touch_min is not None
        else getattr(config, "BANGS_SKIN_TOUCH_MIN", DEFAULT_SKIN_TOUCH_MIN)
    )
    t_bt = float(
        brow_touch_min
        if brow_touch_min is not None
        else getattr(config, "BANGS_BROW_TOUCH_MIN", DEFAULT_BROW_TOUCH_MIN)
    )
    t_miss_mid = float(
        getattr(config, "BANGS_BROWS_MISSING_MID_MIN", DEFAULT_BROWS_MISSING_MID_MIN)
    )

    fringe = np.isin(mask, [fp.CLASS_HAIR, 18])  # hair + hat (fringe mislabel)
    brows = np.isin(mask, [fp.CLASS_L_BROW, fp.CLASS_R_BROW])
    eyes = np.isin(mask, [fp.CLASS_L_EYE, fp.CLASS_R_EYE])
    skin = mask == fp.CLASS_SKIN
    eye_n = int(eyes.sum())
    brow_n = int(brows.sum())
    h, w = mask.shape[:2]

    brow_r = int(getattr(config, "BANGS_BROW_DILATE_PX", DEFAULT_BROW_DILATE_PX))
    if brow_n:
        brows_d = _dilate(brows, brow_r)
        brow_touch = float((fringe & brows_d).sum()) / float(max(int(brows_d.sum()), 1))
    else:
        brow_touch = 0.0

    mid = 0.0
    if eye_n > 20:
        ey = int(np.percentile(np.where(eyes)[0], 15))
        xs = np.where(eyes)[1]
        x0, x1 = int(xs.min()), int(xs.max())
        fw = max(1, x1 - x0)
        band = mask[
            max(0, ey - int(0.10 * h)) : ey,
            max(0, x0 - int(0.15 * fw)) : min(w, x1 + int(0.15 * fw)),
        ]
        if band.size:
            mid = float(np.isin(band, [fp.CLASS_HAIR, 18]).mean())

    brows_missing = eye_n > 50 and brow_n < 0.2 * eye_n

    fallback = 0.0
    if eye_n < 40:
        # Bound fallback to the parsed skin region so background mislabeled as
        # hair/hat above the head (e.g. a pillow or dark wall) cannot stretch
        # the box to the top of the frame and trigger a false bangs hit.
        ys, xs = np.where(skin)
        if len(ys) > 50:
            y0, y1 = int(ys.min()), int(ys.max())
            x0, x1 = int(xs.min()), int(xs.max())
            fh = max(1, y1 - y0)
            fw = max(1, x1 - x0)
            band = mask[
                y0 : y0 + int(0.45 * fh),
                x0 + int(0.2 * fw) : x0 + int(0.8 * fw),
            ]
            if band.size:
                fallback = float(np.isin(band, [fp.CLASS_HAIR, 18]).mean())

    skin_touch = 0.0
    if int(skin.sum()) > 100:
        ys, xs = np.where(skin)
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        fh = max(1, y1 - y0)
        fw = max(1, x1 - x0)
        region = np.zeros_like(mask, dtype=bool)
        region[
            y0 : y0 + int(0.40 * fh),
            x0 + int(0.2 * fw) : x0 + int(0.8 * fw),
        ] = True
        skin_r = int(getattr(config, "BANGS_SKIN_DILATE_PX", DEFAULT_SKIN_DILATE_PX))
        skin_d = _dilate(skin, skin_r) & region
        skin_touch = float((fringe & skin_d).sum()) / float(max(int(skin_d.sum()), 1))

    hit = (
        mid >= t_mid
        or fallback >= t_fb
        or (brows_missing and mid >= t_miss_mid)
        or skin_touch >= t_st
        or brow_touch >= t_bt
    )

    # Per-part diagnostics (dilated neighborhood fringe fraction)
    parts: dict[str, Any] = {}
    part_ids = {
        "l_brow": fp.CLASS_L_BROW,
        "r_brow": fp.CLASS_R_BROW,
        "l_eye": fp.CLASS_L_EYE,
        "r_eye": fp.CLASS_R_EYE,
        "nose": fp.CLASS_NOSE,
        "mouth": (fp.CLASS_MOUTH, fp.CLASS_U_LIP, fp.CLASS_L_LIP),
    }
    for name, ids in part_ids.items():
        part = _part_mask(mask, ids)
        if int(part.sum()) < 8:
            parts[name] = {
                "ratio": 0.0,
                "intersect_pix": 0,
                "oval_pix": 0,
                "hit": False,
            }
            continue
        part_d = _dilate(part, brow_r)
        inter = int((fringe & part_d).sum())
        opix = int(part_d.sum())
        ratio = float(inter) / float(max(opix, 1))
        parts[name] = {
            "ratio": round(ratio, 4),
            "intersect_pix": inter,
            "oval_pix": opix,
            "hit": bool(ratio >= t_bt and inter >= 8),
        }

    ratio = max(mid, brow_touch, skin_touch, fallback)
    return {
        "hit": bool(hit),
        "bangs_on_brows": bool(hit),
        "ratio": round(ratio, 4),
        "frac": round(ratio, 4),
        "mid": round(mid, 4),
        "brow_touch": round(brow_touch, 4),
        "skin_touch": round(skin_touch, 4),
        "fallback": round(fallback, 4),
        "brows_missing": bool(brows_missing),
        "eye_pix": eye_n,
        "brow_pix": brow_n,
        "hair_pix": int(fringe.sum()),
        "thresh_mid": t_mid,
        "thresh_fallback": t_fb,
        "thresh_skin_touch": t_st,
        "thresh_brow_touch": t_bt,
        "thresh_brows_missing_mid": t_miss_mid,
        "parts": parts,
        "l_brow": parts["l_brow"],
        "r_brow": parts["r_brow"],
        "l_eye": parts["l_eye"],
        "r_eye": parts["r_eye"],
        "nose": parts["nose"],
        "mouth": parts["mouth"],
        "reason": "ok",
    }


# Crop around MediaPipe landmarks before BiSeNet when the face is small in a
# wide/distant frame (BiSeNet is trained on CelebAMask-HQ portrait crops and
# loses eyes/brows when a full wide frame is squashed to 512x512).
_SMALL_FACE_MAX_FRAC = 0.40
_CROP_SCALE = 2.2
_CROP_UP_SHIFT = 0.12


def _face_crop_box(
    h: int, w: int, landmarks
) -> tuple[int, int, int, int] | None:
    if landmarks is None or len(landmarks) < 468 or h <= 0 or w <= 0:
        return None
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    if not (np.isfinite(xs).all() and np.isfinite(ys).all()):
        return None
    fx0, fx1 = float(min(xs)), float(max(xs))
    fy0, fy1 = float(min(ys)), float(max(ys))
    fw, fh = fx1 - fx0, fy1 - fy0
    if fw < 8.0 or fh < 8.0:
        return None
    if max(fw / w, fh / h) >= _SMALL_FACE_MAX_FRAC:
        return None
    side = max(fw, fh) * _CROP_SCALE
    cx = (fx0 + fx1) / 2.0
    cy = (fy0 + fy1) / 2.0 - _CROP_UP_SHIFT * fh
    x0 = max(0, int(round(cx - side / 2.0)))
    y0 = max(0, int(round(cy - side / 2.0)))
    x1 = min(w, int(round(cx + side / 2.0)))
    y1 = min(h, int(round(cy + side / 2.0)))
    if (x1 - x0) < 32 or (y1 - y0) < 32:
        return None
    if (x1 - x0) >= w and (y1 - y0) >= h:
        return None
    return (x0, y0, x1, y1)


def _skin_lr_illumination(
    bgr: np.ndarray, mask: np.ndarray, landmarks
) -> dict[str, float] | None:
    """Left vs right cheek LAB L* delta % inside BiSeNet CLASS_SKIN mask."""
    if landmarks is None or len(landmarks) < 468 or mask is None or mask.size == 0:
        return None
    h, w = mask.shape[:2]
    if bgr.shape[0] != h or bgr.shape[1] != w:
        return None
    pts = np.array([(lm.x * w, lm.y * h) for lm in landmarks], dtype=np.float32)
    if not np.isfinite(pts).all():
        return None
    fx0, fx1 = float(pts[:, 0].min()), float(pts[:, 0].max())
    fy0, fy1 = float(pts[:, 1].min()), float(pts[:, 1].max())
    fw, fh = fx1 - fx0, fy1 - fy0
    if fw < 8.0 or fh < 8.0:
        return None
    mid_x = float(pts[168, 0])
    yy, xx = np.mgrid[0:h, 0:w]
    band = (
        (yy >= fy0 + 0.40 * fh)
        & (yy <= fy0 + 0.80 * fh)
        & (xx >= fx0 + 0.10 * fw)
        & (xx <= fx1 - 0.10 * fw)
    )
    skin = mask == fp.CLASS_SKIN
    left = skin & band & (xx < mid_x)
    right = skin & band & (xx >= mid_x)
    if int(left.sum()) < 200 or int(right.sum()) < 200:
        return None
    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) * (100.0 / 255.0)
    left_l = float(L[left].mean())
    right_l = float(L[right].mean())
    mean_l = (left_l + right_l) / 2.0
    if mean_l <= 1e-6:
        return None
    delta_pct = abs(left_l - right_l) / mean_l * 100.0
    return {
        "delta_pct": round(delta_pct, 1),
        "left_L": round(left_l, 1),
        "right_L": round(right_l, 1),
    }


def bangs_on_brows_score(
    bgr: np.ndarray,
    landmarks=None,
) -> dict[str, Any]:
    """Use one BiSeNet mask for bangs and, with MediaPipe, side strands."""
    h, w = bgr.shape[:2]
    crop_box = _face_crop_box(h, w, landmarks)
    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        parse_bgr = bgr[y0:y1, x0:x1]
        cw, ch = float(x1 - x0), float(y1 - y0)
        side_landmarks = [
            SimpleNamespace(x=(lm.x * w - x0) / cw, y=(lm.y * h - y0) / ch)
            for lm in landmarks
        ]
    else:
        parse_bgr = bgr
        side_landmarks = landmarks

    try:
        artifacts = fp.parse_with_artifacts(parse_bgr)
    except FileNotFoundError as e:
        return {
            "frac": 0.0,
            "bangs_on_brows": False,
            "hit": False,
            "pix": 0,
            "reason": "no_model",
            "error": str(e),
        }
    except Exception as e:
        return {
            "frac": 0.0,
            "bangs_on_brows": False,
            "hit": False,
            "pix": 0,
            "reason": "parse_error",
            "error": str(e),
        }

    scores = hair_oval_intersection(artifacts["mask"])
    sides = _side_strands(artifacts["mask"], side_landmarks)
    scores["side_strands"] = sides
    scores["hair_on_cheek"] = any(side["hit"] for side in sides.values())
    scores["skin_lr_illumination"] = _skin_lr_illumination(
        parse_bgr, artifacts["mask"], side_landmarks
    )
    scores["pix"] = int(scores.get("hair_pix") or 0)
    scores["bisenet_overlay_png"] = artifacts["overlay_png"]
    scores["bisenet_mask_png"] = artifacts["mask_png"]
    return scores


def bangs_on_brows(
    bgr: np.ndarray,
    landmarks=None,
    *,
    frac_min: float | None = None,
) -> bool:
    scores = bangs_on_brows_score(bgr, landmarks)
    if frac_min is None:
        return bool(scores.get("bangs_on_brows"))
    return float(scores.get("ratio") or scores.get("frac") or 0.0) >= float(frac_min)
