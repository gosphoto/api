"""Passport photo input gate: MediaPipe Face Landmarker + OpenCV blur."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from . import bangs as bangs_mod
from . import config
from . import ofiq_quality
from . import replicate_sam3
from . import vertical_illum
from .readiness import assess_readiness
from .gate_warnings import (
    soft_warning_for_face_blur,
    soft_warning_for_illumination,
    soft_warning_for_vertical_illumination,
    soft_warnings_for_face_height,
)

log = logging.getLogger("gosphoto-gate")

# MediaPipe Face Mesh indices
_LEFT_EYE_OUTER = 33
_RIGHT_EYE_OUTER = 263
_NOSE_TIP = 1
_CHIN = 152
_FOREHEAD = 10


@dataclass
class GateResult:
    ok: bool
    reason: str | None
    message: str
    face_count: int
    metrics: dict[str, Any]
    warnings: list[str] | None = None
    warning_message: str | None = None
    # BiSeNet analysis artifacts (not exposed in API JSON)
    bisenet_overlay_png: bytes | None = None
    bisenet_mask_png: bytes | None = None
    # SAM 3 beard/mustache mask from a vertical-lighting recheck
    beard_mask_png: bytes | None = None


_MESSAGES = {
    "ok": "Фото подходит для обработки",
    "no_face": "Лицо не найдено — загрузите селфи анфас",
    "multiple_faces": "На фото должно быть одно лицо",
    "pose_yaw": "Смотрите прямо в камеру (слишком сильный поворот головы)",
    "pose_pitch": "Держите голову ровно (не задирайте и не опускайте подбородок)",
    "pose_roll": "Выровняйте голову (не наклоняйте вбок)",
    "blur": "Фото размыто — переснимите при хорошем свете",
    "grayscale": "Черно белое фото не допускается",
    "uneven_lighting": (
        "Свет падает на лицо сбоку, сверху или снизу — Госуслуги такое "
        "не примут. Встаньте лицом к окну или источнику света и переснимите."
    ),
    "bangs_on_brows": (
        "На фото чёлка закрывает брови или глаза — такое фото не примут "
        "на Госуслугах. Поднимите или уберите чёлку с бровей/глаз и "
        "загрузите снова."
    ),
    "hair_on_cheek": (
        "Волосы закрывают часть лица. Уберите пряди за уши, чтобы были "
        "полностью видны брови и скулы, и переснимите фото."
    ),
    "decode_error": "Не удалось прочитать изображение",
}


def face_height_frac_from_landmarks(landmarks) -> float:
    """Normalized forehead→chin height (0–1 of frame)."""
    chin = landmarks[_CHIN]
    forehead = landmarks[_FOREHEAD]
    return float(abs(chin.y - forehead.y))


@lru_cache(maxsize=1)
def _landmarker() -> vision.FaceLandmarker:
    if not config.MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {config.MODEL_PATH}")
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(config.MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=3,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


def warmup() -> None:
    """Load model once at process start."""
    _landmarker()


@lru_cache(maxsize=1)
def _register_heif_opener() -> None:
    """Allow HEIC/HEIF (iPhone) even when uploaded as .jpg."""
    try:
        from pillow_heif import register_heif_opener

        register_heif_opener()
    except ImportError:
        pass


def _decode_image(data: bytes) -> np.ndarray | None:
    """Decode image bytes with EXIF orientation applied (phone selfies)."""
    from io import BytesIO

    from PIL import Image, ImageOps

    _register_heif_opener()
    try:
        pil = Image.open(BytesIO(data))
        pil = ImageOps.exif_transpose(pil)
        if pil.mode not in ("RGB", "L"):
            pil = pil.convert("RGB")
        elif pil.mode == "L":
            pil = pil.convert("RGB")
        rgb = np.array(pil)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        arr = np.frombuffer(data, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _resize_max_side(bgr: np.ndarray, max_side: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    side = max(h, w)
    if side <= max_side:
        return bgr
    scale = max_side / side
    return cv2.resize(
        bgr,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_AREA,
    )


# Flat studio / cutout backdrop (~#FFF) has ~0 Laplacian and drags full-frame
# variance under MIN_BLUR_VARIANCE (p03.jpg: 6.45 whole vs ~10.5 on the person).
_BLUR_IGNORE_LUMA = 250
_BLUR_MIN_SUBJECT_FRAC = 0.12


def _blur_score(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    subject = gray < _BLUR_IGNORE_LUMA
    if int(subject.sum()) >= int(_BLUR_MIN_SUBJECT_FRAC * gray.size):
        return float(lap[subject].var())
    return float(lap.var())


# Face blur: Laplacian on mesh hull after fixed-height resize so phone
# distance / megapixels do not dominate the score.
_FACE_BLUR_TARGET_H = 256
_FACE_BLUR_MIN_PIX = 32


def _face_mesh_mask(bgr: np.ndarray, landmarks) -> np.ndarray | None:
    """Binary mask from face-mesh convex hull (slightly eroded)."""
    h, w = bgr.shape[:2]
    pts = np.array(
        [[int(round(lm.x * w)), int(round(lm.y * h))] for lm in landmarks],
        dtype=np.int32,
    )
    if len(pts) < 3:
        return None
    mask = np.zeros((h, w), dtype=np.uint8)
    hull = cv2.convexHull(pts)
    cv2.fillConvexPoly(mask, hull, 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eroded = cv2.erode(mask, kernel, iterations=1)
    if int(eroded.sum()) >= _FACE_BLUR_MIN_PIX * 255:
        return eroded
    if int(mask.sum()) >= _FACE_BLUR_MIN_PIX * 255:
        return mask
    return None


def _face_blur_score(bgr: np.ndarray, landmarks) -> float | None:
    """Laplacian variance inside face hull, resized to 256px height."""
    mask = _face_mesh_mask(bgr, landmarks)
    if mask is None:
        return None
    ys, xs = np.where(mask > 0)
    if len(xs) < _FACE_BLUR_MIN_PIX:
        return None
    h, w = bgr.shape[:2]
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad = int(0.05 * max(y1 - y0, x1 - x0))
    y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
    y1, x1 = min(h, y1 + pad), min(w, x1 + pad)
    face = bgr[y0:y1, x0:x1]
    face_mask = mask[y0:y1, x0:x1]
    fh, fw = face.shape[:2]
    if fh < 8 or fw < 8:
        return None
    scale = _FACE_BLUR_TARGET_H / float(fh)
    new_w = max(1, int(round(fw * scale)))
    face_r = cv2.resize(
        face, (new_w, _FACE_BLUR_TARGET_H), interpolation=cv2.INTER_AREA
    )
    mask_r = cv2.resize(
        face_mask, (new_w, _FACE_BLUR_TARGET_H), interpolation=cv2.INTER_NEAREST
    )
    gray = cv2.cvtColor(face_r, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    subject = mask_r > 0
    if int(subject.sum()) < _FACE_BLUR_MIN_PIX:
        return float(lap.var())
    return float(lap[subject].var())


def _face_chroma_p90(bgr: np.ndarray, landmarks) -> float:
    """P90 per-pixel chroma inside the face-mesh convex hull (0 = pure gray)."""
    mask = _face_mesh_mask(bgr, landmarks)
    if mask is None:
        return 0.0
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return 0.0
    pix = bgr[ys, xs].astype(np.float32)
    mean = pix.mean(axis=1, keepdims=True)
    chroma = np.sqrt(((pix - mean) ** 2).mean(axis=1))
    return float(np.percentile(chroma, 90))


def _euler_from_matrix(mat4: np.ndarray) -> tuple[float, float, float]:
    """Extract yaw/pitch/roll (degrees) from 4x4 MediaPipe facial transformation matrix.

    MediaPipe camera/face frame: X = right (pitch), Y = up (yaw), Z = forward (2D roll).
    """
    r = mat4[:3, :3]
    sy = math.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(-r[2, 0], sy)
        roll = math.atan2(r[1, 0], r[0, 0])
    else:
        pitch = math.atan2(-r[1, 2], r[1, 1])
        yaw = math.atan2(-r[2, 0], sy)
        roll = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def _pose_from_landmarks(landmarks) -> tuple[float, float, float]:
    """Fallback pose estimate from a few mesh points (degrees)."""
    le = landmarks[_LEFT_EYE_OUTER]
    re = landmarks[_RIGHT_EYE_OUTER]
    nose = landmarks[_NOSE_TIP]
    chin = landmarks[_CHIN]
    forehead = landmarks[_FOREHEAD]

    dx = re.x - le.x
    dy = re.y - le.y
    roll = math.degrees(math.atan2(dy, dx))

    mid_x = (le.x + re.x) / 2
    eye_dist = math.hypot(dx, dy) or 1e-6
    yaw = math.degrees(math.atan2((nose.x - mid_x) / eye_dist, 1.0)) * 1.5

    face_h = abs(chin.y - forehead.y) or 1e-6
    mid_y = (le.y + re.y) / 2
    pitch = math.degrees(math.atan2((nose.y - mid_y) / face_h, 1.0)) * 1.5

    return yaw, pitch, roll


def _encode_jpeg(bgr: np.ndarray, quality: int = 92) -> bytes | None:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else None


def _analyze_bgr(
    bgr: np.ndarray,
) -> tuple[int, float, float, float, float, bool, float, float, Any]:
    """face_count, yaw, pitch, roll, blur, upright, face_cy, face_h, landmarks|None."""
    blur = _blur_score(bgr)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = _landmarker().detect(mp_image)
    face_count = len(result.face_landmarks) if result.face_landmarks else 0
    if face_count != 1:
        return face_count, 0.0, 0.0, 0.0, blur, False, 0.5, 0.0, None

    landmarks = result.face_landmarks[0]
    if (
        result.facial_transformation_matrixes
        and len(result.facial_transformation_matrixes) > 0
    ):
        mat = np.array(result.facial_transformation_matrixes[0]).reshape(4, 4)
        yaw, pitch, roll = _euler_from_matrix(mat)
    else:
        yaw, pitch, roll = _pose_from_landmarks(landmarks)

    chin = landmarks[_CHIN]
    forehead = landmarks[_FOREHEAD]
    upright = chin.y > forehead.y
    face_center_y = float((chin.y + forehead.y) / 2.0)
    face_h_frac = face_height_frac_from_landmarks(landmarks)
    return (
        face_count,
        yaw,
        pitch,
        roll,
        blur,
        upright,
        face_center_y,
        face_h_frac,
        landmarks,
    )


def _pose_score(
    yaw: float,
    pitch: float,
    roll: float,
    upright: bool,
    face_center_y: float = 0.5,
) -> float:
    """Lower is better. Penalize upside-down / low-in-frame faces.

    MediaPipe often paints a canonical upright mesh onto an inverted head near
    the bottom of the frame; chin_below_forehead alone cannot catch that, so we
    also prefer faces higher in the image (typical portrait framing).
    """
    score = abs(yaw) + abs(pitch) + abs(roll)
    if not upright:
        score += 180.0
    score += 50.0 * face_center_y
    return score


@dataclass(frozen=True)
class _Orientation:
    yaw: float
    pitch: float
    roll: float
    blur: float
    upright: bool
    face_cy: float
    face_h: float

    def score(self, *, limit_roll: bool = False) -> float:
        # A false upright mesh on an inverted head can have almost zero roll.
        # Between plausible opposites, cap its advantage at 10% of frame height.
        roll = min(abs(self.roll), 5.0) if limit_roll else self.roll
        return _pose_score(self.yaw, self.pitch, roll, self.upright, self.face_cy)


def upright_image(data: bytes) -> tuple[bytes | None, dict[str, Any]]:
    """
    Pick the best 0/90/180/270 orientation (sideways / inverted phone photos).

    Returns (jpeg_bytes or None, meta). Meta always includes rotation_deg.
    """
    src = _decode_image(data)
    if src is None:
        return None, {"rotation_deg": 0}

    src = _resize_max_side(src, config.MAX_IMAGE_SIDE)
    candidates: dict[int, _Orientation] = {}
    for k in (0, 1, 2, 3):
        cand = src if k == 0 else np.ascontiguousarray(np.rot90(src, k))
        face_count, yaw, pitch, roll, blur, upright, face_cy, face_h, _lm = (
            _analyze_bgr(cand)
        )
        if face_count == 1:
            candidates[k] = _Orientation(
                yaw, pitch, roll, blur, upright, face_cy, face_h
            )

    if not candidates:
        return data, {"rotation_deg": 0}

    # Keep the full pose score for choosing the axis (portrait vs sideways).
    best_k = min(candidates, key=lambda k: candidates[k].score())
    best = candidates[best_k]
    other_k = (best_k + 2) % 4
    other = candidates.get(other_k)
    # Only reconsider a low mesh when the opposite puts the face above center.
    # For similarly framed faces the original roll is a useful tie-breaker.
    if (
        other is not None
        and best.upright
        and other.upright
        and best.face_cy > 0.6
        and other.face_cy < 0.5
        and max(abs(best.roll), abs(other.roll)) <= config.MAX_ROLL_DEG
        and other.score(limit_roll=True) < best.score(limit_roll=True)
    ):
        best_k, best = other_k, other

    meta: dict[str, Any] = {
        "rotation_deg": best_k * 90,
        "upright_yaw": round(best.yaw, 2),
        "upright_pitch": round(best.pitch, 2),
        "upright_roll": round(best.roll, 2),
        "upright_blur": round(best.blur, 2),
        "chin_below_forehead": best.upright,
        "face_center_y": round(best.face_cy, 3),
        "face_height_frac": round(best.face_h, 3),
    }

    if best_k == 0:
        # Keep original bytes when no rotation needed (preserve quality).
        return data, meta

    encoded = _encode_jpeg(np.ascontiguousarray(np.rot90(src, best_k)))
    return encoded, meta


def validate_image(data: bytes, *, allow_bangs: bool = False) -> GateResult:
    bgr = _decode_image(data)
    if bgr is None:
        return GateResult(
            ok=False,
            reason="decode_error",
            message=_MESSAGES["decode_error"],
            face_count=0,
            metrics={},
        )

    bgr = _resize_max_side(bgr, config.MAX_IMAGE_SIDE)
    face_count, yaw, pitch, roll, blur, _upright, _face_cy, face_h, landmarks = (
        _analyze_bgr(bgr)
    )
    metrics: dict[str, Any] = {
        "blur": round(blur, 2),
        "width": int(bgr.shape[1]),
        "height": int(bgr.shape[0]),
        "face_count": face_count,
    }

    if face_count == 0:
        return GateResult(False, "no_face", _MESSAGES["no_face"], 0, metrics)
    if face_count > 1:
        return GateResult(
            False, "multiple_faces", _MESSAGES["multiple_faces"], face_count, metrics
        )

    metrics.update(
        {
            "yaw": round(yaw, 2),
            "pitch": round(pitch, 2),
            "roll": round(roll, 2),
            "face_height_frac": round(face_h, 3),
        }
    )

    bisenet_overlay: bytes | None = None
    bisenet_mask: bytes | None = None
    readiness = assess_readiness(bgr)
    metrics["readiness"] = readiness.as_dict()
    skip_bisenet = bool(readiness.ready)

    face_blur: float | None = None
    if landmarks is not None:
        chroma_p90 = _face_chroma_p90(bgr, landmarks)
        metrics["face_chroma_p90"] = round(chroma_p90, 2)
        if chroma_p90 < config.MIN_FACE_CHROMA_P90:
            return GateResult(
                False, "grayscale", _MESSAGES["grayscale"], 1, metrics
            )
        face_blur = _face_blur_score(bgr, landmarks)
        if face_blur is not None:
            metrics["face_blur"] = round(face_blur, 2)
        if not skip_bisenet:
            bangs_scores = bangs_mod.bangs_on_brows_score(bgr, landmarks)
            bisenet_overlay = bangs_scores.pop("bisenet_overlay_png", None)
            bisenet_mask = bangs_scores.pop("bisenet_mask_png", None)
            metrics["bangs"] = bangs_scores
            bangs_hit = bool(bangs_scores.get("bangs_on_brows"))
            cheek_hit = bool(bangs_scores.get("hair_on_cheek"))
            log.info(
                "Hair check allow_bangs=%s bangs_on_brows=%s hair_on_cheek=%s score_reason=%s",
                allow_bangs,
                bangs_hit,
                cheek_hit,
                bangs_scores.get("reason"),
            )
            if bangs_hit and not allow_bangs:
                log.info("Hair check reject bangs_on_brows")
                # Pose is otherwise measured later; keep pitch on this reject
                # so the site can warn about both hair and a nod.
                ofiq_sig = ofiq_quality.quality_signals(bgr)
                ofiq_pose = ofiq_sig.get("head_pose") if ofiq_sig else None
                if ofiq_pose is not None:
                    metrics["ofiq_pose"] = {
                        "yaw_deg": round(ofiq_pose["yaw_deg"], 2),
                        "pitch_deg": round(ofiq_pose["pitch_deg"], 2),
                        **(
                            {"roll_deg": round(ofiq_pose["roll_deg"], 2)}
                            if "roll_deg" in ofiq_pose
                            else {}
                        ),
                        "yaw_scalar": round(ofiq_pose["yaw_scalar"], 1),
                        "pitch_scalar": round(ofiq_pose["pitch_scalar"], 1),
                    }
                return GateResult(
                    False,
                    "bangs_on_brows",
                    _MESSAGES["bangs_on_brows"],
                    1,
                    metrics,
                    bisenet_overlay_png=bisenet_overlay,
                    bisenet_mask_png=bisenet_mask,
                )
            if bangs_hit and allow_bangs:
                log.info("Hair check allow bangs_on_brows through hair_fix")

    if abs(yaw) > config.MAX_YAW_DEG:
        return GateResult(
            False,
            "pose_yaw",
            _MESSAGES["pose_yaw"],
            1,
            metrics,
            bisenet_overlay_png=bisenet_overlay,
            bisenet_mask_png=bisenet_mask,
        )
    if abs(pitch) > config.MAX_PITCH_DEG:
        return GateResult(
            False,
            "pose_pitch",
            _MESSAGES["pose_pitch"],
            1,
            metrics,
            bisenet_overlay_png=bisenet_overlay,
            bisenet_mask_png=bisenet_mask,
        )
    if abs(roll) > config.MAX_ROLL_DEG:
        return GateResult(
            False,
            "pose_roll",
            _MESSAGES["pose_roll"],
            1,
            metrics,
            bisenet_overlay_png=bisenet_overlay,
            bisenet_mask_png=bisenet_mask,
        )

    # Subject trash floor + face-normalized sharpness (passport soft-blur).
    if blur < config.MIN_BLUR_VARIANCE:
        metrics["blur_low"] = True
        return GateResult(
            False,
            "blur",
            _MESSAGES["blur"],
            1,
            metrics,
            bisenet_overlay_png=bisenet_overlay,
            bisenet_mask_png=bisenet_mask,
        )
    if (
        config.GATE_FACE_BLUR_REJECT > 0
        and face_blur is not None
        and face_blur < config.GATE_FACE_BLUR_REJECT
    ):
        metrics["blur_low"] = True
        return GateResult(
            False,
            "blur",
            _MESSAGES["blur"],
            1,
            metrics,
            bisenet_overlay_png=bisenet_overlay,
            bisenet_mask_png=bisenet_mask,
        )

    # OFIQ quality vector (one pass): IlluminationUniformity + HeadPoseYaw/Pitch.
    ofiq_sig = ofiq_quality.quality_signals(bgr)
    illum = ofiq_sig.get("illumination") if ofiq_sig else None
    ofiq_pose = ofiq_sig.get("head_pose") if ofiq_sig else None
    illum_scalar: float | None = None
    ofiq_pitch: float | None = None
    ofiq_yaw: float | None = None

    if ofiq_pose is not None:
        ofiq_yaw = ofiq_pose["yaw_deg"]
        ofiq_pitch = ofiq_pose["pitch_deg"]
        metrics["ofiq_pose"] = {
            "yaw_deg": round(ofiq_yaw, 2),
            "pitch_deg": round(ofiq_pitch, 2),
            **(
                {"roll_deg": round(ofiq_pose["roll_deg"], 2)}
                if "roll_deg" in ofiq_pose
                else {}
            ),
            "yaw_scalar": round(ofiq_pose["yaw_scalar"], 1),
            "pitch_scalar": round(ofiq_pose["pitch_scalar"], 1),
        }
        if config.GATE_OFIQ_YAW_REJECT > 0 and abs(ofiq_yaw) > config.GATE_OFIQ_YAW_REJECT:
            return GateResult(
                False,
                "pose_yaw",
                _MESSAGES["pose_yaw"],
                1,
                metrics,
                bisenet_overlay_png=bisenet_overlay,
                bisenet_mask_png=bisenet_mask,
            )
        if config.GATE_OFIQ_PITCH_REJECT > 0 and abs(ofiq_pitch) > config.GATE_OFIQ_PITCH_REJECT:
            return GateResult(
                False,
                "pose_pitch",
                _MESSAGES["pose_pitch"],
                1,
                metrics,
                bisenet_overlay_png=bisenet_overlay,
                bisenet_mask_png=bisenet_mask,
            )

    if illum is not None:
        illum_scalar = illum["scalar"]
        metrics["ofiq_illumination"] = {
            "scalar": round(illum["scalar"], 1),
            "raw": round(illum["raw"], 4),
        }
        if illum["scalar"] < config.GATE_ILLUM_SCALAR_REJECT:
            return GateResult(
                False,
                "uneven_lighting",
                _MESSAGES["uneven_lighting"],
                1,
                metrics,
                bisenet_overlay_png=bisenet_overlay,
                bisenet_mask_png=bisenet_mask,
            )

    # Upper↔lower face L* — catches monitor/under-chin fill OFIQ L/R misses.
    # A beard can darken the lower band on an otherwise even face. SAM 3 runs
    # only when that check would already reject; failure keeps the reject.
    vert_delta: float | None = None
    beard_mask_png: bytes | None = None
    if landmarks is not None:
        vert = vertical_illum.vertical_illumination_delta(bgr, landmarks)
        if vert is not None:
            vert_delta = vert["delta_pct"]
            metrics["vertical_illumination"] = {
                "delta_pct": round(vert["delta_pct"], 1),
                "upper_L": round(vert["upper_L"], 1),
                "lower_L": round(vert["lower_L"], 1),
            }
            if vert["delta_pct"] >= config.GATE_VERT_ILLUM_REJECT:
                if skip_bisenet:
                    return GateResult(
                        False,
                        "uneven_lighting",
                        _MESSAGES["uneven_lighting"],
                        1,
                        metrics,
                    )
                recheck = _recheck_vertical_without_beard(bgr, landmarks, vert)
                metrics["vertical_illumination_beard"] = recheck["metrics"]
                beard_mask_png = recheck.get("mask_png")
                if recheck["passed"] and recheck.get("vert") is not None:
                    vert = recheck["vert"]
                    vert_delta = vert["delta_pct"]
                else:
                    return GateResult(
                        False,
                        "uneven_lighting",
                        _MESSAGES["uneven_lighting"],
                        1,
                        metrics,
                        bisenet_overlay_png=bisenet_overlay,
                        bisenet_mask_png=bisenet_mask,
                        beard_mask_png=beard_mask_png,
                    )

    skin_lr = (metrics.get("bangs") or {}).get("skin_lr_illumination")
    if skin_lr is not None:
        metrics["skin_lr_illumination"] = skin_lr
        if (
            config.GATE_SKIN_LR_ILLUM_REJECT > 0
            and skin_lr["delta_pct"] >= config.GATE_SKIN_LR_ILLUM_REJECT
        ):
            return GateResult(
                False,
                "uneven_lighting",
                _MESSAGES["uneven_lighting"],
                1,
                metrics,
                bisenet_overlay_png=bisenet_overlay,
                bisenet_mask_png=bisenet_mask,
                beard_mask_png=beard_mask_png,
            )

    warnings, warning_message = soft_warnings_for_face_height(face_h)
    illum_warnings, illum_message = soft_warning_for_illumination(illum_scalar)
    if illum_warnings:
        warnings = warnings + illum_warnings
        if illum_message:
            warning_message = (
                f"{warning_message}\n\n{illum_message}"
                if warning_message
                else illum_message
            )
    vert_warnings, vert_message = soft_warning_for_vertical_illumination(
        vert_delta
    )
    if vert_warnings:
        for w in vert_warnings:
            if w not in warnings:
                warnings = warnings + [w]
        if vert_message and (
            not warning_message or vert_message not in warning_message
        ):
            warning_message = (
                f"{warning_message}\n\n{vert_message}"
                if warning_message
                else vert_message
            )
    blur_warnings, blur_message = soft_warning_for_face_blur(face_blur)
    if blur_warnings:
        warnings = warnings + blur_warnings
        if blur_message:
            warning_message = (
                f"{warning_message}\n\n{blur_message}"
                if warning_message
                else blur_message
            )
    return GateResult(
        True,
        None,
        _MESSAGES["ok"],
        1,
        metrics,
        warnings=warnings or None,
        warning_message=warning_message,
        bisenet_overlay_png=bisenet_overlay,
        bisenet_mask_png=bisenet_mask,
        beard_mask_png=beard_mask_png,
    )


def _recheck_vertical_without_beard(bgr, landmarks, vert: dict) -> dict:
    """Remeasure vertical fill with beard pixels excluded.

    Always returns a dict. passed is True only when a mask was measured and
    the no-beard delta is below the reject threshold. Any other outcome keeps
    the original reject (fail closed).
    """
    base = {
        "original_delta_pct": round(float(vert["delta_pct"]), 1),
        "passed": False,
    }
    if not config.GATE_BEARD_SAM3:
        base["skipped"] = "disabled"
        return {"passed": False, "metrics": base, "mask_png": None, "vert": None}
    if not (config.REPLICATE_API_TOKEN or "").strip():
        base["skipped"] = "no_token"
        return {"passed": False, "metrics": base, "mask_png": None, "vert": None}
    try:
        mask, sam_meta = replicate_sam3.segment_facial_hair(bgr)
    except Exception as exc:
        log.warning("SAM 3 beard recheck failed: %s", exc)
        base["error"] = str(exc)[:200]
        return {"passed": False, "metrics": base, "mask_png": None, "vert": None}

    mask_png = replicate_sam3.mask_png_bytes(mask)
    base["excluded_frac"] = round(float(mask.mean()), 4)
    base["elapsed_sec"] = sam_meta.get("elapsed_sec")
    base["scores"] = sam_meta.get("scores")
    masked = vertical_illum.vertical_illumination_delta(
        bgr, landmarks, exclude_mask=mask
    )
    if masked is None:
        base["remeasured"] = False
        base["no_beard_delta_pct"] = None
        return {
            "passed": False,
            "metrics": base,
            "mask_png": mask_png,
            "vert": None,
        }
    base["remeasured"] = True
    base["no_beard_delta_pct"] = round(float(masked["delta_pct"]), 1)
    base["no_beard_upper_L"] = round(float(masked["upper_L"]), 1)
    base["no_beard_lower_L"] = round(float(masked["lower_L"]), 1)
    passed = masked["delta_pct"] < config.GATE_VERT_ILLUM_REJECT
    base["passed"] = passed
    return {
        "passed": passed,
        "metrics": base,
        "mask_png": mask_png,
        "vert": masked if passed else None,
    }


def prepare_upload(
    data: bytes, *, allow_bangs: bool = False
) -> tuple[bytes, GateResult]:
    """
    Auto-upright sideways uploads, then run gate on the oriented frame.

    Downstream (Riverflow) must use the returned bytes.
    allow_bangs keeps a brow-covering fringe from stopping the gate so the
    caller can continue into the hair-clear edit. Other checks still apply.
    """
    oriented, upright_meta = upright_image(data)
    if oriented is None:
        return data, GateResult(
            False,
            "decode_error",
            _MESSAGES["decode_error"],
            0,
            upright_meta,
        )
    gate = validate_image(oriented, allow_bangs=allow_bangs)
    gate.metrics = {**gate.metrics, **upright_meta}
    return oriented, gate
