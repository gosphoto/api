"""OFIQ (ISO/IEC 29794-5) illumination-uniformity measure via python-ofiq.

Wraps the BSI reference implementation. Models live in OFIQ_DATA_DIR
(prod: /app/ofiq-data, mounted from /var/lib/gosphoto/ofiq-data —
resources.eulisa.europa.eu is unreachable from RU hosts, mirror release:
github.com/gosphoto/ofiq-models).

The native pipeline is NOT thread-safe → every call is serialized on one
module lock. The singleton initializes lazily so importing this module never
requires the models (unit tests mock OFIQ and never touch the data dir).
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import cv2
import numpy as np

from . import config

log = logging.getLogger(__name__)

_lock = threading.Lock()
_instance: Any = None
_init_error: Exception | None = None


def _get_ofiq() -> Any:
    """Lazy singleton OFIQ(). Re-raises the cached init error on later calls."""
    global _instance, _init_error
    if _instance is not None:
        return _instance
    if _init_error is not None:
        raise _init_error
    with _lock:
        if _instance is not None:
            return _instance
        if _init_error is not None:
            raise _init_error
        try:
            from ofiq import OFIQ

            _instance = OFIQ()
            log.info("OFIQ pipeline initialized")
        except Exception as e:  # ConfigError, missing models, etc.
            _init_error = e
            log.warning("OFIQ unavailable: %s", e)
            raise
    return _instance


def warmup() -> None:
    """Load models once at startup; failure is logged, never fatal."""
    if not config.OFIQ_ENABLED:
        return
    try:
        _get_ofiq()
    except Exception:
        pass


def _find_measure(vec: dict, canonical: str) -> dict | None:
    """Extract a named OFIQ measure entry, tolerant to key spelling."""
    target = canonical.replace("_", "").replace(" ", "").lower()
    for key, value in vec.items():
        if key.replace("_", "").replace(" ", "").lower() == target:
            return value if isinstance(value, dict) else None
    return None


def _extract_head_pose(vec: dict) -> dict[str, float] | None:
    """Extract HeadPoseYaw / HeadPosePitch / HeadPoseRoll (raw deg + scalar)."""
    yaw = _find_measure(vec, "HeadPoseYaw")
    pitch = _find_measure(vec, "HeadPosePitch")
    roll = _find_measure(vec, "HeadPoseRoll")
    if not yaw or not pitch:
        return None
    if yaw.get("raw") is None or pitch.get("raw") is None:
        return None
    out: dict[str, float] = {
        "yaw_deg": float(yaw["raw"]),
        "yaw_scalar": float(yaw.get("scalar") or 0.0),
        "pitch_deg": float(pitch["raw"]),
        "pitch_scalar": float(pitch.get("scalar") or 0.0),
    }
    if roll and roll.get("raw") is not None:
        out["roll_deg"] = float(roll["raw"])
        out["roll_scalar"] = float(roll.get("scalar") or 0.0)
    return out


def quality_signals(bgr: np.ndarray) -> dict[str, Any] | None:
    """Return {"illumination": ..., "head_pose": ...} from one OFIQ pass.

    Returns None when disabled, OFIQ unavailable, no face found, or on error.
    Callers must treat None as "no opinion", never as a reject.
    """
    if not config.OFIQ_ENABLED:
        return None
    try:
        ofiq = _get_ofiq()
        # Full-res phone shots take ~25 s/image on CPU; measure the same frame
        # the gate sees (MAX_IMAGE_SIDE) — calibrated at 1600 px.
        h, w = bgr.shape[:2]
        side = max(h, w)
        if side > config.MAX_IMAGE_SIDE:
            scale = config.MAX_IMAGE_SIDE / side
            bgr = cv2.resize(
                bgr,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        with _lock:
            vec = ofiq.vector_quality(rgb, include_raw=True)
    except Exception as e:
        log.info("OFIQ quality skipped: %s", e)
        return None
    if not isinstance(vec, dict):
        return None
    illum_entry = _find_measure(vec, "IlluminationUniformity")
    illum = None
    if (
        illum_entry
        and illum_entry.get("scalar") is not None
        and illum_entry.get("raw") is not None
    ):
        illum = {
            "scalar": float(illum_entry["scalar"]),
            "raw": float(illum_entry["raw"]),
        }
    head_pose = _extract_head_pose(vec)
    if illum is None and head_pose is None:
        return None
    return {"illumination": illum, "head_pose": head_pose}


def illumination_scalar(bgr: np.ndarray) -> dict[str, float] | None:
    """Return {"scalar": 0-100, "raw": 0-1} or None when there is no signal."""
    signals = quality_signals(bgr)
    if not signals:
        return None
    return signals.get("illumination")
