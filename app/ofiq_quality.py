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


def _find_illumination(vec: dict) -> dict | None:
    """Extract the IlluminationUniformity entry, tolerant to key spelling."""
    for key, value in vec.items():
        if key.replace("_", "").replace(" ", "").lower() == "illuminationuniformity":
            return value if isinstance(value, dict) else None
    return None


def illumination_scalar(bgr: np.ndarray) -> dict[str, float] | None:
    """Return {"scalar": 0-100, "raw": 0-1} or None when there is no signal.

    None means: disabled, OFIQ unavailable, no face found, or any pipeline
    error — callers must treat None as "no opinion", never as a reject.
    """
    if not config.OFIQ_ENABLED:
        return None
    try:
        ofiq = _get_ofiq()
        # Full-res phone shots take ~25 s/image on CPU; the measure is
        # histogram-based and scale-robust, so measure the same frame the
        # gate sees (MAX_IMAGE_SIDE) — calibrated at 1600 px.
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
        log.info("OFIQ illumination skipped: %s", e)
        return None
    entry = _find_illumination(vec if isinstance(vec, dict) else {})
    if not entry:
        return None
    scalar = entry.get("scalar")
    raw = entry.get("raw")
    if scalar is None or raw is None:
        return None
    return {"scalar": float(scalar), "raw": float(raw)}
