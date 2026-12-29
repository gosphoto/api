"""After passport payment, promote the preview Gemini edit to full digital/print.

The webhook does not wait. Resume payments and a repeated mark_paid do not start this.
No Riverflow Pro call — CPU crop from archived edit_gemini.jpg only.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import config
from . import results
from .brightness import (
    DEFAULT_BRIGHTNESS,
    DEFAULT_CONTRAST,
    DEFAULT_SATURATION,
    apply_adjust,
    is_contrast_dirty,
    is_dirty,
    is_saturation_dirty,
    parse_brightness,
    parse_contrast,
    parse_saturation,
)
from .pairs import EDIT_GEMINI, EDIT_SKIP, resolve_pair_dir

log = logging.getLogger("gosphoto-gate")

_lock = threading.Lock()
_inflight: set[str] = set()


def _stored_status(meta: dict) -> str | None:
    full = meta.get("full")
    if isinstance(full, dict):
        status = full.get("status")
        return status if isinstance(status, str) else None
    if isinstance(full, str):
        return full
    return None


def files_ready(result_id: str) -> bool:
    folder = results.result_dir(result_id)
    return (folder / "digital.jpg").is_file() and (folder / "print.jpg").is_file()


def public_status(result_id: str, meta: dict) -> str | None:
    """Status the page may show. None until the passport is paid."""
    if not meta.get("paid"):
        return None
    if files_ready(result_id):
        return "ready"
    if _stored_status(meta) == "error":
        return "error"
    return "pending"


def _set_status(result_id: str, status: str) -> None:
    results.set_full_status(result_id, status)


def load_source_bytes(meta: dict) -> bytes | None:
    rel = meta.get("source_pair")
    if not isinstance(rel, str) or not rel or rel.startswith(("/", "\\")) or ".." in rel:
        return None
    root = Path(config.PAIRS_DIR).resolve()
    folder = (root / rel).resolve()
    if folder != root and root not in folder.parents:
        return None
    if not folder.is_dir():
        return None
    matches = sorted(p for p in folder.glob("in.*") if p.is_file())
    if not matches:
        return None
    try:
        return matches[0].read_bytes()
    except OSError as e:
        log.warning("Failed to read pair source %s: %s", matches[0], e)
        return None


def _decode_jpeg_bgr(data: bytes) -> np.ndarray | None:
    if not data:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return bgr


def _paid_precrop_bytes(pair_dir) -> tuple[bytes | None, str]:
    """Gemini pre-crop, skip pre-crop, or original upload."""
    for name in (EDIT_GEMINI, EDIT_SKIP):
        path = pair_dir / name
        if path.is_file():
            try:
                return path.read_bytes(), name
            except OSError as e:
                log.warning("Paid promote read failed path=%s: %s", path, e)
                return None, name
    matches = sorted(p for p in pair_dir.glob("in.*") if p.is_file())
    if not matches:
        return None, "missing"
    try:
        return matches[0].read_bytes(), matches[0].name
    except OSError as e:
        log.warning("Paid promote read failed path=%s: %s", matches[0], e)
        return None, matches[0].name


def promote_paid_from_edit_gemini(result_id: str, meta: dict) -> bool:
    """Crop+print from archived pre-crop (Gemini, skip, or in.*) into digital/print."""
    from .crop import encode_jpeg, run_crop_stage
    from .main import _print_payload

    pair_dir = resolve_pair_dir(meta.get("source_pair"))
    if pair_dir is None:
        log.info("Paid promote skip id=%s reason=pair_dir_missing", result_id)
        return False
    edit_bytes, source_name = _paid_precrop_bytes(pair_dir)
    if not edit_bytes:
        log.info("Paid promote skip id=%s reason=%s_missing", result_id, source_name)
        return False
    log.info("Paid promote source id=%s file=%s", result_id, source_name)
    bgr = _decode_jpeg_bgr(edit_bytes)
    if bgr is None:
        log.warning("Paid promote decode failed id=%s", result_id)
        return False
    preset = config.resolve_doc_preset(meta.get("doc_type"))
    out_w = int(preset["width"])
    out_h = int(preset["height"])
    dpi = int(preset["dpi"])
    jpeg_max = int(preset["jpeg_max_bytes"])
    try:
        cropped, crop_metrics, compliance = run_crop_stage(
            bgr, width=out_w, height=out_h, dpi=dpi
        )
        # Neutral (pre-brightness) passport frame: source for later slider rebakes.
        base_jpeg = encode_jpeg(cropped, max_bytes=jpeg_max, dpi=dpi)
        try:
            brightness = parse_brightness(meta.get("brightness", DEFAULT_BRIGHTNESS))
        except ValueError:
            brightness = DEFAULT_BRIGHTNESS
        try:
            contrast = parse_contrast(meta.get("contrast", DEFAULT_CONTRAST))
        except ValueError:
            contrast = DEFAULT_CONTRAST
        try:
            saturation = parse_saturation(meta.get("saturation", DEFAULT_SATURATION))
        except ValueError:
            saturation = DEFAULT_SATURATION
        if (
            is_dirty(brightness)
            or is_contrast_dirty(contrast)
            or is_saturation_dirty(saturation)
        ):
            rgb = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
            adjusted = apply_adjust(rgb, brightness, contrast, saturation)
            cropped = cv2.cvtColor(np.asarray(adjusted, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            jpeg = encode_jpeg(cropped, max_bytes=jpeg_max, dpi=dpi)
        else:
            jpeg = base_jpeg
        print_jpeg, print_sheet = _print_payload(cropped, include_base64=False)
    except Exception as e:
        log.warning("Paid promote crop failed id=%s: %s", result_id, e)
        return False
    compliance = {
        **compliance,
        "jpeg_bytes": len(jpeg),
        "jpeg_max_bytes": jpeg_max,
        "jpeg_size_ok": len(jpeg) <= jpeg_max,
    }
    print_meta = {
        k: print_sheet[k]
        for k in ("width", "height", "dpi", "copies", "bytes", "size_cm", "mime", "layout")
        if k in print_sheet
    }
    try:
        results.write_digital_base(result_id, base_jpeg)
    except Exception as e:
        log.warning("Paid promote digital_base write failed id=%s: %s", result_id, e)
    ok = results.attach_paid_jpegs(
        result_id,
        jpeg,
        print_jpeg,
        crop=crop_metrics,
        compliance=compliance,
        print_sheet=print_meta,
        mark_ready=False,
    )
    if ok:
        # attach_paid_jpegs already mirrors all results/* into source_pair
        log.info(
            "Paid promote ready id=%s digital_bytes=%s print_bytes=%s",
            result_id,
            len(jpeg),
            len(print_jpeg),
        )
    return ok


def _generate(result_id: str) -> None:
    if files_ready(result_id):
        _set_status(result_id, "ready")
        return
    meta = results.load_meta(result_id) or {}
    ok = promote_paid_from_edit_gemini(result_id, meta)
    if not ok:
        log.warning("full render promote failed id=%s", result_id)
        _set_status(result_id, "error")
        return
    _set_status(result_id, "ready")
    log.info("Paid full frame ready id=%s", result_id)


def _run(result_id: str) -> None:
    try:
        _generate(result_id)
    except Exception:
        log.exception("full render crashed id=%s", result_id)
        _set_status(result_id, "error")
    finally:
        with _lock:
            _inflight.discard(result_id)


def ensure_started(result_id: str, *, retry_error: bool = False) -> None:
    """Start the paid full frame once. A ready result is left alone."""
    if not results.is_valid_result_id(result_id):
        return
    meta = results.load_meta(result_id)
    if not meta or not meta.get("paid"):
        return
    if files_ready(result_id):
        if _stored_status(meta) != "ready":
            _set_status(result_id, "ready")
        return
    stored = _stored_status(meta)
    with _lock:
        if result_id in _inflight:
            return
        if stored == "error" and not retry_error:
            return
        _inflight.add(result_id)
    _set_status(result_id, "pending")
    threading.Thread(
        target=_run,
        args=(result_id,),
        name=f"full-{result_id[:8]}",
        daemon=True,
    ).start()


def wait_until_ready(result_id: str, timeout_sec: float = 180) -> str:
    """Block until the full frame is ready, failed, or the wait runs out."""
    ensure_started(result_id, retry_error=False)
    deadline = time.monotonic() + timeout_sec
    while True:
        meta = results.load_meta(result_id) or {}
        status = public_status(result_id, meta)
        if status in ("ready", "error"):
            return status
        if time.monotonic() >= deadline:
            return status or "pending"
        time.sleep(0.4)
