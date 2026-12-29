"""Step 1 — edit selfie: normalize + white studio background.

No passport crop here. Output is a cleaned full-frame portrait ready for /api/crop.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import cv2
import numpy as np

from . import config
from .bg import last_cutout_backend, prepare_for_cutout, white_background_local
from .compose_bg import composite_on_white, decontaminate_alpha_colors
from .baldness import analyze_baldness
from .face_protect import (
    align_edit_to_original,
    face_protect_mask,
    roll_align_bgr,
)
from .gate import _analyze_bgr, _decode_image, _resize_max_side
from .edit_router import choose_edit_model
from .holey_hair import assess_holey_hair_risk
from .clothing import normalize_clothing
from . import bangs as bangs_mod
from .openrouter import (
    build_gosuslugi_edit_prompt,
    edit_selfie,
    edit_selfie_resume,
    edit_selfie_riverflow,
    hair_needs_clear,
)
from .replicate_bg import ReplicateBgError, remove_background

log = logging.getLogger("gosphoto-gate")


def score_hair_before_edit(bgr: np.ndarray | None) -> dict[str, Any]:
    """Score bangs / cheek hair on the frame that will go to Gemini. Fail-open."""
    if bgr is None or getattr(bgr, "size", 0) == 0:
        return {
            "reason": "parse_error",
            "hair_on_cheek": False,
            "bangs_on_brows": False,
        }
    try:
        landmarks = _analyze_bgr(bgr)[-1]
        scores = bangs_mod.bangs_on_brows_score(bgr, landmarks)
        scores.pop("bisenet_overlay_png", None)
        scores.pop("bisenet_mask_png", None)
        return scores
    except Exception as e:
        log.warning("Pre-edit hair score failed: %s", e)
        return {
            "reason": "parse_error",
            "hair_on_cheek": False,
            "bangs_on_brows": False,
            "error": str(e)[:200],
        }


def _bgr_from_edit_bytes(raw: bytes) -> np.ndarray | None:
    decoded = _decode_any(raw)
    if decoded is None:
        return None
    if decoded.ndim == 2:
        return cv2.cvtColor(decoded, cv2.COLOR_GRAY2BGR)
    if decoded.ndim == 3 and decoded.shape[2] == 4:
        return composite_on_white(decoded)
    return decoded


def _pre_edit_roll_deskew(orig_jpg: bytes) -> tuple[bytes, np.ndarray | None, dict[str, Any]]:
    """Eye-line roll-align before Gemini. Fail-open to the input JPEG."""
    meta: dict[str, Any] = {"applied": False, "roll_deg": 0.0}
    bgr = _bgr_from_edit_bytes(orig_jpg)
    if bgr is None:
        meta["reason"] = "decode_failed"
        return orig_jpg, None, meta
    aligned, roll_deg = roll_align_bgr(bgr)
    meta["roll_deg"] = round(float(roll_deg), 2)
    if abs(roll_deg) < 0.15:
        meta["reason"] = "already_level"
        return orig_jpg, aligned, meta
    ok, buf = cv2.imencode(".jpg", aligned, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        meta["reason"] = "encode_failed"
        return orig_jpg, bgr, meta
    meta["applied"] = True
    return buf.tobytes(), aligned, meta


def _pad_square_white(bgr: np.ndarray) -> np.ndarray:
    """Pad BGR image with solid white to a square so LivePortrait crop_factor=2.5 never hits black edges."""
    h, w = bgr.shape[:2]
    side = max(h, w)
    if h == side and w == side:
        return bgr
    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = bgr
    return canvas


def _post_edit_pose_fix(
    out_bgr: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Level head pitch/yaw via Replicate LivePortrait after Gemini when OFIQ exceeds ±5°. Fail-open."""
    meta: dict[str, Any] = {"applied": False}
    if not config.POSE_FIX_ENABLED:
        meta["reason"] = "disabled"
        return out_bgr, meta
    if not config.REPLICATE_API_TOKEN:
        meta["reason"] = "no_token"
        return out_bgr, meta

    try:
        from . import ofiq_quality

        sig = ofiq_quality.quality_signals(out_bgr) or {}
        hp = sig.get("head_pose") or {}
        pitch = hp.get("pitch_deg")
        yaw = hp.get("yaw_deg")
    except Exception as e:
        meta["reason"] = f"ofiq_error:{e}"
        return out_bgr, meta

    if pitch is None and yaw is None:
        meta["reason"] = "ofiq_unavailable"
        return out_bgr, meta

    pitch_f = float(pitch or 0.0)
    yaw_f = float(yaw or 0.0)
    meta["in_pitch_deg"] = round(pitch_f, 2)
    meta["in_yaw_deg"] = round(yaw_f, 2)

    need_pitch = abs(pitch_f) > float(config.POSE_FIX_PITCH_MIN_DEG)
    need_yaw = abs(yaw_f) > float(config.POSE_FIX_YAW_MIN_DEG)
    if not need_pitch and not need_yaw:
        meta["reason"] = "within_tolerance"
        return out_bgr, meta

    rot_pitch = -pitch_f if need_pitch else 0.0
    rot_yaw = -yaw_f if need_yaw else 0.0
    padded = _pad_square_white(out_bgr)
    ok, buf = cv2.imencode(".jpg", padded, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        meta["reason"] = "encode_failed"
        return out_bgr, meta
    try:
        from .replicate_pose import fix_head_pose

        fixed_jpg, rep_meta = fix_head_pose(
            buf.tobytes(),
            rotate_pitch=rot_pitch,
            rotate_yaw=rot_yaw,
            crop_factor=2.5,
        )
        fixed_bgr = _bgr_from_edit_bytes(fixed_jpg)
        if fixed_bgr is None:
            meta["reason"] = "decode_fixed_failed"
            return out_bgr, meta
        meta.update(rep_meta)
        meta["applied"] = True
        meta["_post_pose_jpeg"] = fixed_jpg
        try:
            out_hp = (ofiq_quality.quality_signals(fixed_bgr) or {}).get("head_pose") or {}
            if out_hp.get("pitch_deg") is not None:
                meta["out_pitch_deg"] = round(float(out_hp["pitch_deg"]), 2)
            if out_hp.get("yaw_deg") is not None:
                meta["out_yaw_deg"] = round(float(out_hp["yaw_deg"]), 2)
        except Exception:
            pass
        log.info(
            "Post-edit pose fix applied in_pitch=%.2f out_pitch=%s in_yaw=%.2f out_yaw=%s time=%ss",
            pitch_f,
            meta.get("out_pitch_deg"),
            yaw_f,
            meta.get("out_yaw_deg"),
            meta.get("total_time"),
        )
        return fixed_bgr, meta
    except Exception as e:
        log.warning("Post-edit pose fix failed (fail-open): %s", e)
        meta["reason"] = f"error:{e}"
        return out_bgr, meta


def _maybe_pose_face_protect(
    pre_bgr: np.ndarray,
    gemini_bgr: np.ndarray,
    *,
    prefer_pre_cutout: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Always keep the Gemini frame. Pose fallback no longer restores pre-cutout."""
    return gemini_bgr, {
        "applied": False,
        "mode": None,
        "reason": "keep_gemini",
        "prefer_pre_cutout": bool(prefer_pre_cutout),
    }


def _pre_edit_replicate_cutout(orig_jpg: bytes) -> tuple[bytes, dict[str, Any]]:
    """Cutout via Replicate → white composite → JPEG for Gemini.

    Fail-open: on any error return the original JPEG and meta.ok=False.
    """
    meta: dict[str, Any] = {
        "applied": False,
        "ok": False,
        "model": config.REPLICATE_BG_MODEL,
    }
    if not config.PRE_EDIT_REPLICATE_CUTOUT:
        meta["reason"] = "disabled"
        return orig_jpg, meta
    if not config.REPLICATE_API_TOKEN:
        meta["reason"] = "no_token"
        log.warning("Pre-edit Replicate cutout skipped: REPLICATE_API_TOKEN empty")
        return orig_jpg, meta
    try:
        png, cut_meta = remove_background(orig_jpg, mime="image/jpeg")
        meta.update(cut_meta)
        decoded = _decode_any(png)
        if decoded is None:
            raise ReplicateBgError("cutout PNG decode failed")
        decontaminate = bool(config.PRE_EDIT_DECONTAMINATE)
        if decontaminate and decoded.ndim == 3 and decoded.shape[2] == 4:
            decoded = decontaminate_alpha_colors(decoded)
        on_white = composite_on_white(decoded)
        ok, buf = cv2.imencode(".jpg", on_white, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise ReplicateBgError("cutout JPEG re-encode failed")
        meta["applied"] = True
        meta["ok"] = True
        meta["decontaminate"] = decontaminate
        return buf.tobytes(), meta
    except Exception as exc:
        meta["ok"] = False
        meta["applied"] = False
        meta["error"] = str(exc)[:400]
        status = getattr(exc, "status", None)
        if status is not None:
            meta["error_status"] = status
        if status == 429:
            log.error(
                "Pre-edit Replicate cutout 429 after retries (fail-open) err=%s body=%s",
                exc,
                str(getattr(exc, "body", None))[:300],
            )
        else:
            log.warning("Pre-edit Replicate cutout failed (fail-open): %s", exc)
        return orig_jpg, meta


def _uniform_max_side(bgr: np.ndarray, max_side: int) -> np.ndarray:
    """Scale preserving aspect — never squash to another frame's HxW."""
    h, w = bgr.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return bgr
    scale = max_side / float(m)
    return cv2.resize(
        bgr,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def run_edit_riverflow(
    data: bytes,
    mime: str = "image/jpeg",
    *,
    model: str | None = None,
    reasoning: str | None = None,
    clothing: str | None = None,
    clothing_color: str | None = None,
    hair_scores: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """White-bg edit. `model` overrides the router so one request cannot switch another."""
    clothing_key, color_key = normalize_clothing(clothing, clothing_color)
    src = _decode_image(data)
    if src is None:
        raise RuntimeError("decode_error")
    src_p = prepare_for_cutout(src)
    src_p = _resize_max_side(src_p, config.MAX_IMAGE_SIDE)

    ok, buf = cv2.imencode(".jpg", src_p, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("encode_for_riverflow_failed")
    orig_jpg = buf.tobytes()
    holey = assess_holey_hair_risk(src_p)
    crown = analyze_baldness(src_p)
    orig_jpg, pre_cutout = _pre_edit_replicate_cutout(orig_jpg)
    # Deskew roll before Gemini so it does not invent yaw while "fixing" tilt.
    orig_jpg, pre_bgr, deskew_meta = _pre_edit_roll_deskew(orig_jpg)
    # Transient bytes for pair archive (main pops before meta.json).
    pre_cutout_jpeg = orig_jpg if pre_cutout.get("ok") else b""
    if hair_scores is None:
        score_bgr = pre_bgr if pre_bgr is not None else _bgr_from_edit_bytes(orig_jpg)
        hair_scores = score_hair_before_edit(score_bgr)
    edit_prompt = build_gosuslugi_edit_prompt(
        clothing_key, color_key, hair_scores=hair_scores
    )
    hair_prompt_meta = {
        "hit": hair_needs_clear(hair_scores),
        "applied": hair_needs_clear(hair_scores),
        "hair_on_cheek": bool((hair_scores or {}).get("hair_on_cheek")),
        "sides": (hair_scores or {}).get("side_strands"),
        "reason": (hair_scores or {}).get("reason"),
    }

    if model:
        use_model = model
        route_meta = {"model": model, "reason": "explicit"}
        log.info("Edit route model=%s reason=explicit", use_model)
    else:
        route = choose_edit_model(src_p)
        use_model = route.model
        route_meta = route.as_dict()
        log.info(
            "Edit route model=%s reason=%s scores=%s",
            route.model,
            route.reason,
            route.scores,
        )
    log.info(
        "Gemini edit prompt hair_clear=%s hair_on_cheek=%s prompt=%s",
        hair_prompt_meta["applied"],
        hair_prompt_meta["hair_on_cheek"],
        edit_prompt,
    )
    raw = edit_selfie_riverflow(
        orig_jpg,
        mime="image/jpeg",
        model=use_model,
        prompt=edit_prompt,
        reasoning=reasoning,
        use_gosuslugi_scoring=True,
    )
    decoded = _decode_any(raw)
    if decoded is None:
        raise RuntimeError("Riverflow decode failed")
    out = composite_on_white(decoded)
    out = _uniform_max_side(out, config.MAX_IMAGE_SIDE)

    pose_fallback: dict[str, Any] = {"applied": False, "reason": "no_pre_bgr"}
    if pre_bgr is not None:
        out, pose_fallback = _maybe_pose_face_protect(pre_bgr, out)
        pose_fallback["crown_gap_ratio"] = round(float(crown.gap_ratio), 3)

    # Level head pitch/yaw (>5°) via LivePortrait AFTER Gemini so Gemini never redraws hair from 512x512.
    out, pose_fix_meta = _post_edit_pose_fix(out)

    bg_mode = config.RIVERFLOW_BG_MODE or "solid"
    cutout = "riverflow" if "riverflow" in use_model.lower() else "openrouter_edit"
    used_reasoning = (
        reasoning
        if reasoning is not None
        else (config.RIVERFLOW_REASONING if cutout == "riverflow" else None)
    )
    meta_out = {
        "model": use_model,
        "cutout": cutout,
        "pre_cutout": pre_cutout,
        "pre_edit_deskew": deskew_meta,
        "pre_edit_pose_fix": pose_fix_meta,
        "pose_fallback": pose_fallback,
        "edit_route": route_meta,
        "holey_hair": holey,
        "crown_gap": crown.as_dict(),

        "background_mode": bg_mode,
        "background_hex_color": (
            config.RIVERFLOW_BG_HEX if bg_mode == "solid" else None
        ),
        "image_size": config.RIVERFLOW_IMAGE_SIZE,
        "reasoning": used_reasoning,
        "face_protected": bool(pose_fallback.get("applied")),
        "passes": 1,
        "prompt": "gosuslugi_riverflow",
        "hair_prompt": hair_prompt_meta,
        "clothing": clothing_key,
        "clothing_color": color_key,
        "src_size": [int(src_p.shape[1]), int(src_p.shape[0])],
        "kept_model_aspect": True,
        "width": int(out.shape[1]),
        "height": int(out.shape[0]),
    }
    if pre_cutout_jpeg:
        meta_out["_pre_cutout_jpeg"] = pre_cutout_jpeg
    post_pose_jpeg = pose_fix_meta.pop("_post_pose_jpeg", b"")
    if post_pose_jpeg:
        meta_out["_post_pose_jpeg"] = post_pose_jpeg
    return out, meta_out


def run_preview_edit(
    image_bytes: bytes,
    *,
    clothing: str | None = None,
    clothing_color: str | None = None,
    hair_scores: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Screen preview on Gemini 2.5 Flash Image. The paid frame stays on Pro."""
    out, meta = run_edit_riverflow(
        image_bytes,
        mime="image/jpeg",
        model=config.RIVERFLOW_MODEL,
        reasoning=None,
        clothing=clothing,
        clothing_color=clothing_color,
        hair_scores=hair_scores,
    )
    meta["preview"] = True
    return out, meta


def _gentle_light_outside_face(bgr: np.ndarray) -> np.ndarray:
    """Mild CLAHE only outside the face zone — never paste/align another frame."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    l_out = cv2.addWeighted(l, 0.55, l2, 0.45, 0)
    lit = cv2.cvtColor(cv2.merge([l_out, a, b]), cv2.COLOR_LAB2BGR)
    protect = face_protect_mask(bgr)
    if protect is None:
        return bgr
    m = protect[:, :, None]
    return (bgr.astype(np.float32) * m + lit.astype(np.float32) * (1.0 - m)).astype(
        np.uint8
    )


def edit_selfie_local(bgr: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Local cutout on white. No face paste/align — that shifts features off the head."""
    src = prepare_for_cutout(bgr)
    src = _resize_max_side(src, config.MAX_IMAGE_SIDE)
    edited = white_background_local(src)
    edited = _gentle_light_outside_face(edited)
    return edited, {
        "cutout": last_cutout_backend,
        "face_protected": True,
        "face_protect": {
            "model": "local_person",
            "applied": True,
            "align": "none",
            "composite": "local_person_white_bg",
        },
        "width": int(edited.shape[1]),
        "height": int(edited.shape[0]),
    }


def _decode_any(raw: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)


def _person_alpha_on_white(local_bgr: np.ndarray) -> np.ndarray:
    """Soft 0..1 person matte from a white-bg cutout (no landmark warp)."""
    gray = cv2.cvtColor(local_bgr, cv2.COLOR_BGR2GRAY)
    f = local_bgr.astype(np.float32)
    chroma = np.linalg.norm(f - f.mean(axis=2, keepdims=True), axis=2)
    hard = ((gray < 248) | (chroma > 10)).astype(np.uint8) * 255
    hard = cv2.morphologyEx(hard, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        (hard > 0).astype(np.uint8), connectivity=8
    )
    if num > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        hard = ((labels == largest).astype(np.uint8)) * 255
    # Slight erode so silueta fringe/bg crumbs don't stick
    hard = cv2.erode(hard, np.ones((3, 3), np.uint8), iterations=1)
    alpha = cv2.GaussianBlur(hard, (0, 0), 1.2).astype(np.float32) / 255.0
    return np.clip(alpha, 0.0, 1.0)


def _edit_openrouter(
    data: bytes,
    mime: str,
    src: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Identity-safe white bg: full local person, never paste/warp a face layer.

    OpenRouter redraws the head in a different place in-frame; compositing it
    under/over the local face always looks 'съехало'. Keep OR available for
    labs via EDIT_USE_OR_PIXELS=1, default off.
    """
    src_p = prepare_for_cutout(src)
    src_p = _resize_max_side(src_p, config.MAX_IMAGE_SIDE)
    local = white_background_local(src_p)

    use_or_pixels = os.getenv("EDIT_USE_OR_PIXELS", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    or_meta: dict[str, Any] = {"or_pixels": False}
    if use_or_pixels:
        raw = edit_selfie(data, mime=mime)
        decoded = _decode_any(raw)
        if decoded is None:
            raise RuntimeError("Edited image decode failed")
        edited = composite_on_white(decoded)
        aligned, did_align = align_edit_to_original(local, edited)
        person = _person_alpha_on_white(local)
        # Hard matte — no soft OR ghost at edges
        hard = (person >= 0.55).astype(np.float32)
        hard = cv2.GaussianBlur(hard, (0, 0), 0.6)
        a = hard[:, :, None]
        white = np.full_like(local, 255, dtype=np.float32)
        # Background = white (not OR person ghosts); person = local only
        out = (white * (1.0 - a) + local.astype(np.float32) * a).astype(np.uint8)
        or_meta = {
            "or_pixels": True,
            "or_aligned": did_align,
            "note": "OR aligned but discarded outside hard local matte",
        }
    else:
        # Pure local person on white — face cannot shift relative to head
        person = _person_alpha_on_white(local)
        hard = (person >= 0.45).astype(np.float32)
        hard = cv2.GaussianBlur(hard, (0, 0), 0.8)
        a = hard[:, :, None]
        white = np.full_like(local, 255, dtype=np.float32)
        out = (white * (1.0 - a) + local.astype(np.float32) * a).astype(np.uint8)

    return out, {
        "model": config.OPENROUTER_IMAGE_MODEL if use_or_pixels else last_cutout_backend,
        "cutout": "openrouter+local" if use_or_pixels else last_cutout_backend,
        "face_protected": True,
        "face_protect": {
            "model": "local_person_matte",
            "applied": True,
            "align": "none",
            "composite": "local_person_white_bg",
            **or_meta,
        },
        "face_source": last_cutout_backend,
        "width": int(out.shape[1]),
        "height": int(out.shape[0]),
    }


def prepare_skip_edit(data: bytes) -> tuple[np.ndarray, dict[str, Any]]:
    """Crop-only path: already-studio input, no Riverflow / no bleach."""
    src = _decode_image(data)
    if src is None:
        raise RuntimeError("decode_error")
    src_p = prepare_for_cutout(src)
    src_p = _resize_max_side(src_p, config.MAX_IMAGE_SIDE)
    out = src_p
    return out, {
        "stage": "edit",
        "model": None,
        "cutout": "skip_edit",
        "skipped_riverflow": True,
        "skipped_gemini": True,
        "background_mode": "passthrough",
        "face_protected": True,
        "passes": 0,
        "src_size": [int(src_p.shape[1]), int(src_p.shape[0])],
        "width": int(out.shape[1]),
        "height": int(out.shape[0]),
    }


def run_edit_stage(
    data: bytes,
    mime: str = "image/jpeg",
    *,
    model: str | None = None,
    allow_fallback: bool = True,
    clothing: str | None = None,
    clothing_color: str | None = None,
    hair_scores: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Stage 1 entry: bytes → edited BGR (white bg, not cropped).

    An explicit model never falls back to a local cutout: a second, different
    photo must not be saved as the paid frame.
    """
    if model:
        edited, rf_meta = run_edit_riverflow(
            data,
            mime=mime,
            model=model,
            clothing=clothing,
            clothing_color=clothing_color,
            hair_scores=hair_scores,
        )
        meta: dict[str, Any] = {"stage": "edit"}
        meta.update(rf_meta)
        return edited, meta

    backend = (config.EDIT_BACKEND or "riverflow").strip().lower()
    has_or_key = bool(config.OPENROUTER_API_KEY)
    use_riverflow = backend in ("riverflow", "openrouter", "auto") and has_or_key
    allow_local = backend in ("local", "auto", "riverflow", "openrouter", "")

    meta: dict[str, Any] = {"stage": "edit"}
    river_err: Exception | None = None

    src = _decode_image(data)
    if src is None:
        raise RuntimeError("decode_error")

    if use_riverflow:
        try:
            edited, rf_meta = run_edit_riverflow(
                data,
                mime=mime,
                clothing=clothing,
                clothing_color=clothing_color,
                hair_scores=hair_scores,
            )
            meta.update(rf_meta)
            return edited, meta
        except Exception as e:
            river_err = e
            log.warning("Riverflow edit failed, falling back to local: %s", e)
            if not allow_fallback or (backend == "riverflow" and not allow_local):
                raise

    if allow_fallback and allow_local:
        try:
            edited, local_meta = edit_selfie_local(src)
            meta.update(local_meta)
            meta["model"] = local_meta.get("cutout", "mediapipe")
            if river_err is not None:
                meta["riverflow_fallback"] = str(river_err)[:200]
            return edited, meta
        except Exception as e:
            if river_err:
                raise river_err
            raise e

    if river_err:
        raise river_err
    raise RuntimeError(f"No edit backend available (EDIT_BACKEND={backend})")


def run_resume_suit_edit(
    data: bytes,
    mime: str = "image/jpeg",
) -> tuple[bytes, dict[str, Any]]:
    """Generate business-suit resume JPEG from original selfie. Raises on failure."""
    if not config.OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not configured")
    src = _decode_image(data)
    if src is None:
        raise RuntimeError("decode_error")
    src_p = prepare_for_cutout(src)
    src_p = _resize_max_side(src_p, config.MAX_IMAGE_SIDE)
    ok, buf = cv2.imencode(".jpg", src_p, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("encode_for_resume_failed")
    raw = edit_selfie_resume(buf.tobytes(), mime="image/jpeg")
    decoded = _decode_any(raw)
    if decoded is None:
        raise RuntimeError("resume decode failed")
    if decoded.ndim == 2:
        out = cv2.cvtColor(decoded, cv2.COLOR_GRAY2BGR)
    elif decoded.shape[2] == 4:
        out = composite_on_white(decoded)
    else:
        out = decoded
    out = _uniform_max_side(out, config.MAX_IMAGE_SIDE)
    ok2, out_buf = cv2.imencode(
        ".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY]
    )
    if not ok2:
        raise RuntimeError("resume_jpeg_encode_failed")
    jpeg = out_buf.tobytes()
    meta = {
        "stage": "resume_suit",
        "model": config.RIVERFLOW_MODEL,
        "prompt": "resume_suit",
        "bytes": len(jpeg),
        "width": int(out.shape[1]),
        "height": int(out.shape[0]),
    }
    return jpeg, meta
