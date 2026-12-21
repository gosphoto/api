from __future__ import annotations

import asyncio
import base64
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import cv2

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from concurrent.futures import ThreadPoolExecutor
from . import config
from . import compliance as compliance_mod
from . import doc_metrics as doc_metrics_mod
from . import feedback as feedback_mod
from . import ofiq_quality
from . import payments as payments_mod
from . import vertical_illum
from . import progress_events as progress_events_mod
from . import result_email as result_email_mod
from . import torso as torso_mod
from .bg import warmup_cutout
from .brightness import (
    DEFAULT_BRIGHTNESS,
    DEFAULT_CONTRAST,
    DEFAULT_SATURATION,
    parse_brightness,
    parse_contrast,
    parse_saturation,
)
from .contrast_match import match_face_contrast
from .crop import encode_jpeg, run_crop_stage
from .clothing import (
    DEFAULT_CLOTHING,
    DEFAULT_CLOTHING_COLOR,
    normalize_clothing,
)
from .edit import run_edit_stage, run_preview_edit, run_resume_suit_edit
from . import face_parse as face_parse_mod
from .gate import (
    _analyze_bgr,
    _decode_image,
    _resize_max_side,
    prepare_upload,
    warmup,
    validate_image,
)
from .preview import PREVIEW_MAX_SIDE, make_preview_jpeg
from .openrouter import OpenRouterError
from .readiness import assess_readiness
from .pairs import (
    EDIT_GEMINI,
    EDIT_LIVEPORTRAIT,
    EDIT_REPLICATE,
    OUT_GEMINI,
    PREVIEW_DIGITAL,
    PREVIEW_PRINT,
    PRINT,
    encode_pre_crop_jpeg,
    save_pair,
)
from .print_sheet import encode_print_jpeg, make_print_sheet_bgr
from .process_cache import lookup as process_cache_lookup
from .process_cache import put as process_cache_put
from .rejecteds import save_rejected
from . import results as results_mod
from .results import (
    is_paid,
    is_paid_resume,
    is_valid_result_id,
    load_file,
    load_meta,
    save_preview_result,
)
from .tochka import TochkaError, get_tochka_client

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("gosphoto-gate")

ALLOWED_CT = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "application/octet-stream",
}


def _print_payload(passport_bgr, *, include_base64: bool = True) -> tuple[bytes, dict]:
    sheet_bgr, sheet_meta = make_print_sheet_bgr(passport_bgr)
    sheet_jpeg = encode_print_jpeg(sheet_bgr)
    payload = {
        "mime": "image/jpeg",
        "width": sheet_meta["width"],
        "height": sheet_meta["height"],
        "dpi": sheet_meta["dpi"],
        "size_cm": sheet_meta["size_cm"],
        "copies": sheet_meta["copies"],
        "layout": sheet_meta["layout"],
        "bytes": len(sheet_jpeg),
        "meta": sheet_meta,
    }
    if include_base64:
        payload["image_base64"] = base64.b64encode(sheet_jpeg).decode("ascii")
    return sheet_jpeg, payload


def _require_paid(result_id: str) -> None:
    if not is_valid_result_id(result_id) or not load_meta(result_id):
        raise HTTPException(status_code=404, detail="Result not found")
    if not is_paid(result_id):
        log.info("payment event=download_denied result_id=%s product=passport", result_id)
        raise HTTPException(
            status_code=403,
            detail="Payment required. Pay via POST /api/result/{id}/pay",
        )


def _require_paid_resume(result_id: str) -> None:
    if not is_valid_result_id(result_id) or not load_meta(result_id):
        raise HTTPException(status_code=404, detail="Result not found")
    if not is_paid_resume(result_id):
        log.info("payment event=download_denied result_id=%s product=resume", result_id)
        raise HTTPException(
            status_code=403,
            detail="Payment required. Pay via POST /api/result/{id}/pay-resume",
        )


def _result_public_payload(result_id: str, meta: dict) -> dict:
    paid = bool(meta.get("paid"))
    paid_resume = bool(meta.get("paid_resume"))
    resume_offer = bool(meta.get("resume_offer"))
    print_meta = meta.get("print_sheet") or {}
    body = {
        "ok": True,
        "result_id": result_id,
        "result_path": f"/result/{result_id}",
        "mime": meta.get("mime") or "image/jpeg",
        "width": meta.get("width") or config.PASSPORT_WIDTH,
        "height": meta.get("height") or config.PASSPORT_HEIGHT,
        "dpi": meta.get("dpi") or config.PASSPORT_DPI,
        "doc_type": meta.get("doc_type") or config.DEFAULT_DOC_TYPE,
        "doc_label": meta.get("doc_label")
        or config.DOC_PRESETS[config.DEFAULT_DOC_TYPE]["label"],
        "compliance": compliance_mod.apply_pass(meta.get("compliance") or {}),
        "print_sheet": print_meta,
        "preview_digital_url": f"/api/result/{result_id}/preview_digital.jpg",
        "preview_print_url": f"/api/result/{result_id}/preview_print.jpg",
        "view_digital_url": f"/api/result/{result_id}/view_digital.jpg",
        "view_path": f"/result/{result_id}/view",
        "paid": paid,
        "price_kopecks": config.PRICE_KOPECKS,
        "price_rub": payments_mod.price_rub(),
        "resume_offer": resume_offer,
        "paid_resume": paid_resume,
        "price_resume_kopecks": config.RESUME_PRICE_KOPECKS,
        "price_resume_rub": payments_mod.resume_price_rub(),
        "gate": meta.get("gate"),
        "crop": meta.get("crop"),
        "saved_at": meta.get("saved_at"),
        "torso_ok": bool(meta.get("torso_ok")),
    }
    try:
        body["brightness"] = parse_brightness(meta.get("brightness", DEFAULT_BRIGHTNESS))
    except ValueError:
        body["brightness"] = DEFAULT_BRIGHTNESS
    try:
        body["contrast"] = parse_contrast(meta.get("contrast", DEFAULT_CONTRAST))
    except ValueError:
        body["contrast"] = DEFAULT_CONTRAST
    try:
        body["saturation"] = parse_saturation(
            meta.get("saturation", DEFAULT_SATURATION)
        )
    except ValueError:
        body["saturation"] = DEFAULT_SATURATION
    from . import full_render

    body["brightness_editable"] = (
        results_mod.result_dir(result_id) / results_mod.DIGITAL_BASE_FILE
    ).is_file()
    full = full_render.public_status(result_id, meta) if paid else None
    body["full"] = full
    variants_out: list[dict] = []
    if paid and full == "ready":
        body["digital_url"] = f"/api/result/{result_id}/digital.jpg"
        body["print_url"] = f"/api/result/{result_id}/print.jpg"
        # Legacy dual-variant orders only: new pays have no meta.variants.
        raw_variants = meta.get("variants")
        if isinstance(raw_variants, list):
            for v in raw_variants:
                if not isinstance(v, dict):
                    continue
                vid = v.get("id")
                digital_name = v.get("digital")
                print_name = v.get("print")
                if not isinstance(vid, str) or not isinstance(digital_name, str):
                    continue
                if digital_name not in results_mod.ALLOWED_FILES:
                    continue
                if not load_file(result_id, digital_name):
                    continue
                entry = {
                    "id": vid,
                    "label": v.get("label")
                    or results_mod.VARIANT_LABELS.get(vid)
                    or vid,
                    "digital_url": f"/api/result/{result_id}/{digital_name}",
                    "print_url": (
                        f"/api/result/{result_id}/{print_name}"
                        if isinstance(print_name, str)
                        and print_name in results_mod.ALLOWED_FILES
                        else None
                    ),
                }
                prev_d = v.get("preview_digital")
                prev_p = v.get("preview_print")
                if isinstance(prev_d, str) and prev_d in results_mod.ALLOWED_FILES:
                    entry["preview_digital_url"] = (
                        f"/api/result/{result_id}/{prev_d}"
                    )
                if isinstance(prev_p, str) and prev_p in results_mod.ALLOWED_FILES:
                    entry["preview_print_url"] = (
                        f"/api/result/{result_id}/{prev_p}"
                    )
                variants_out.append(entry)
    else:
        body["digital_url"] = None
        body["print_url"] = None
    body["variants"] = variants_out
    if resume_offer:
        body["preview_resume_url"] = f"/api/result/{result_id}/preview_resume.jpg"
        body["resume_url"] = (
            f"/api/result/{result_id}/resume.jpg" if paid_resume else None
        )
    else:
        body["preview_resume_url"] = None
        body["resume_url"] = None
    return body


def _guess_mime(filename: str | None, content_type: str | None) -> str:
    ct = (content_type or "").lower()
    if ct in ("image/png", "image/webp", "image/jpeg", "image/jpg"):
        return "image/jpeg" if ct == "image/jpg" else ct
    name = (filename or "").lower()
    if name.endswith(".png"):
        return "image/png"
    if name.endswith(".webp"):
        return "image/webp"
    return "image/jpeg"


async def _payment_sync_loop(stop: asyncio.Event) -> None:
    interval = config.PAYMENT_SYNC_INTERVAL_SECONDS
    if interval <= 0:
        await stop.wait()
        return
    while not stop.is_set():
        try:
            await asyncio.to_thread(payments_mod.sync_all_pending)
        except Exception as e:
            log.warning("Payment sync failed: %s", e)
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    log.info("Loading Face Landmarker from %s", config.MODEL_PATH)
    warmup()
    try:
        torso_mod.warmup()
        log.info(
            "Pose torso ready model=%s upsell=%s",
            config.POSE_MODEL_PATH,
            config.RESUME_UPSELL_ENABLED,
        )
    except Exception as e:
        log.warning("Pose warmup failed (resume upsell may skip): %s", e)
    try:
        warmup_cutout()
        log.info("Cutout ready backend=%s", config.EDIT_CUTOUT)
    except Exception as e:
        log.warning("Cutout warmup failed (will retry on request): %s", e)
    try:
        face_parse_mod.warmup()
        log.info("BiSeNet ready model=%s", config.BISENET_MODEL_PATH)
    except Exception as e:
        log.warning("BiSeNet warmup failed (bangs gate may skip): %s", e)
    ofiq_quality.warmup()
    log.info("OFIQ lighting gate enabled=%s", config.OFIQ_ENABLED)
    log.info(
        "Gate ready; edit_backend=%s riverflow=%s cutout=%s openrouter=%s "
        "payments=%s payments_dir=%s free_unlock=%s resume_upsell=%s resume_price=%s",
        config.EDIT_BACKEND,
        config.RIVERFLOW_MODEL,
        config.EDIT_CUTOUT,
        "set" if config.OPENROUTER_API_KEY else "MISSING",
        "tochka" if config.TOCHKA_ACCESS_TOKEN else "stub",
        config.PAYMENTS_DIR,
        config.FREE_DOWNLOAD_UNLOCK,
        config.RESUME_UPSELL_ENABLED,
        payments_mod.resume_price_rub(),
    )
    if config.TOCHKA_ACCESS_TOKEN:
        try:
            code = await asyncio.to_thread(get_tochka_client().resolve_customer_code)
            log.info("Tochka customerCode ready: %s", code)
        except Exception as e:
            log.warning("Tochka customerCode resolve failed at startup: %s", e)
    stop = asyncio.Event()
    sync_task = asyncio.create_task(_payment_sync_loop(stop))
    try:
        yield
    finally:
        stop.set()
        sync_task.cancel()
        try:
            await sync_task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="Gosphoto photo gate", version="0.12.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "gosphoto-gate",
        "version": "0.12.0",
        "pipeline": ["gate", "readiness|riverflow", "crop", "print_10x15"],
        "edit_backend": config.EDIT_BACKEND,
        "skip_edit_if_ready": config.SKIP_EDIT_IF_READY,
        "riverflow_model": config.RIVERFLOW_MODEL,
        "riverflow_bg_mode": config.RIVERFLOW_BG_MODE,
        "edit_cutout": config.EDIT_CUTOUT,
        "openrouter": bool(config.OPENROUTER_API_KEY),
        "smtp": bool(config.SMTP_PASSWORD),
        "payments": "tochka" if config.TOCHKA_ACCESS_TOKEN else "stub",
        "price_rub": payments_mod.price_rub(),
        "price_resume_rub": payments_mod.resume_price_rub(),
        "resume_upsell": config.RESUME_UPSELL_ENABLED,
        "free_download_unlock": config.FREE_DOWNLOAD_UNLOCK,
        "note": (
            "/api/process/stream or /api/process → "
            "gate → readiness|riverflow (+ optional resume suit) → crop → result_id"
        ),
    }


@app.post("/api/validate")
async def validate(file: UploadFile = File(...)):
    ct = (file.content_type or "").lower()
    if ct and ct not in ALLOWED_CT and not ct.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image uploads are allowed")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large (max {config.MAX_UPLOAD_BYTES} bytes)",
        )

    _oriented, result = prepare_upload(data)
    if not result.ok:
        save_rejected(
            data,
            reason=result.reason,
            message=result.message,
            metrics=result.metrics,
            filename=file.filename,
            bisenet_overlay_png=result.bisenet_overlay_png,
            bisenet_mask_png=result.bisenet_mask_png,
        )
    body: dict = {
        "ok": result.ok,
        "reason": result.reason,
        "message": result.message,
        "face_count": result.face_count,
        "metrics": result.metrics,
        "warnings": list(result.warnings or []),
    }
    if result.warning_message:
        body["warning_message"] = result.warning_message
    return JSONResponse(body)


@app.get("/api/validate")
def validate_info():
    return {
        "method": "POST multipart field 'file'",
        "max_bytes": config.MAX_UPLOAD_BYTES,
        "checks": [
            "face_count",
            "yaw",
            "pitch",
            "roll",
            "blur",
            "face_height_frac_warn",
        ],
        "warn_face_height_frac": config.WARN_FACE_HEIGHT_FRAC,
    }


async def _read_upload(file: UploadFile) -> bytes:
    ct = (file.content_type or "").lower()
    if ct and ct not in ALLOWED_CT and not ct.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image uploads are allowed")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large (max {config.MAX_UPLOAD_BYTES} bytes)",
        )
    return data


@app.post("/api/edit")
async def edit_only(file: UploadFile = File(...), format: str = "json"):
    """Step 1: white background + normalize. No passport crop."""
    data = await _read_upload(file)
    data, gate = prepare_upload(data)
    if not gate.ok:
        save_rejected(
            data,
            reason=gate.reason,
            message=gate.message,
            metrics=gate.metrics,
            filename=file.filename,
            bisenet_overlay_png=gate.bisenet_overlay_png,
            bisenet_mask_png=gate.bisenet_mask_png,
        )
        return JSONResponse(
            {
                "ok": False,
                "stage": "gate",
                "reason": gate.reason,
                "message": gate.message,
                "metrics": gate.metrics,
            }
        )

    mime = _guess_mime(file.filename, file.content_type)
    try:
        edited, edit_meta = run_edit_stage(data, mime=mime)
    except OpenRouterError as e:
        raise HTTPException(
            status_code=502,
            detail={"message": str(e), "provider_status": e.status, "body": e.body},
        ) from e
    except Exception as e:
        log.exception("Edit stage failed")
        raise HTTPException(status_code=502, detail=f"Edit failed: {e}") from e

    jpeg = encode_jpeg(edited)
    if format in ("jpeg", "print"):
        raise HTTPException(
            status_code=403,
            detail="Прямое скачивание отключено. Используйте /api/process → страница результата.",
        )

    return JSONResponse(
        {
            "ok": True,
            "stage": "edit",
            "message": "Фон и свет подготовлены — можно кропать",
            "mime": "image/jpeg",
            "width": int(edited.shape[1]),
            "height": int(edited.shape[0]),
            "edit": edit_meta,
            "gate": gate.metrics,
        }
    )


@app.post("/api/crop")
async def crop_only(file: UploadFile = File(...), format: str = "json"):
    """Step 2: passport 35×45 crop from an already-edited (white bg) photo."""
    data = await _read_upload(file)
    bgr = _decode_image(data)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Cannot decode image")

    try:
        cropped, crop_metrics, compliance = run_crop_stage(bgr)
    except Exception as e:
        log.exception("Crop stage failed")
        raise HTTPException(status_code=502, detail=f"Crop failed: {e}") from e

    jpeg = encode_jpeg(cropped)
    print_jpeg, print_sheet = _print_payload(cropped, include_base64=False)
    compliance = {
        **compliance,
        "jpeg_bytes": len(jpeg),
        "jpeg_max_bytes": config.JPEG_MAX_BYTES,
        "jpeg_size_ok": len(jpeg) <= config.JPEG_MAX_BYTES,
    }
    if format in ("jpeg", "print"):
        raise HTTPException(
            status_code=403,
            detail="Прямое скачивание отключено. Используйте /api/process → страница результата.",
        )

    print_meta = {
        k: print_sheet[k]
        for k in ("width", "height", "dpi", "copies", "bytes", "size_cm", "mime", "layout")
        if k in print_sheet
    }
    return JSONResponse(
        {
            "ok": True,
            "stage": "crop",
            "message": "Кадр 35×45 + лист 10×15 (4 фото)",
            "mime": "image/jpeg",
            "width": config.PASSPORT_WIDTH,
            "height": config.PASSPORT_HEIGHT,
            "dpi": config.PASSPORT_DPI,
            "print_sheet": print_meta,
            "crop": crop_metrics,
            "compliance": compliance,
        }
    )


_EDIT_UNEVEN_LIGHTING_MESSAGE = (
    "Не удалось выровнять освещение — загрузите другое фото, снятое лицом к свету"
)


class _LightingReject(Exception):
    """Post-edit L/R or vertical lighting still bad after one retry."""

    def __init__(
        self,
        scalar: float | None,
        raw: float | None,
        *,
        vertical: dict | None = None,
    ):
        super().__init__(
            f"illumination scalar={scalar} raw={raw} vertical={vertical}"
        )
        self.scalar = scalar
        self.raw = raw
        self.vertical = vertical


def _vertical_meta_from_bgr(bgr) -> dict[str, float] | None:
    """Upper↔lower delta on edited frame; None = no opinion."""
    if bgr is None:
        return None
    try:
        *_rest, landmarks = _analyze_bgr(bgr)
    except Exception as e:
        log.info("Post-edit vertical landmarks skipped: %s", e)
        return None
    return vertical_illum.vertical_illumination_delta(bgr, landmarks)


def _record_lighting_meta(
    meta: dict, illum: dict | None, vert: dict | None
) -> None:
    if illum is not None:
        meta["ofiq_illumination"] = {
            "scalar": round(illum["scalar"], 1),
            "raw": round(illum["raw"], 4),
        }
    if vert is not None:
        meta["vertical_illumination"] = {
            "delta_pct": round(vert["delta_pct"], 1),
            "upper_L": round(vert["upper_L"], 1),
            "lower_L": round(vert["lower_L"], 1),
        }


def _edit_lighting_ok(illum: dict | None, vert: dict | None) -> bool:
    """None signals never fail; confirmed bad OFIQ or vertical fails."""
    if illum is not None and illum["scalar"] < config.EDIT_ILLUM_SCALAR_MIN:
        return False
    if vert is not None and vert["delta_pct"] >= config.EDIT_VERT_ILLUM_MAX:
        return False
    return True


def _ensure_edit_lighting(edited, edit_meta: dict, retry_edit):
    """OFIQ L/R + vertical illumination on edited BGR; one edit retry.

    retry_edit() reruns the same edit stage for the same input and returns
    (edited, edit_meta). "No signal" (None) never blocks; a provider error
    inside the retry keeps the first result (user must not pay for our
    provider flake). Raises _LightingReject only on a confirmed repeat fail.
    """
    illum = ofiq_quality.illumination_scalar(edited)
    vert = _vertical_meta_from_bgr(edited)
    _record_lighting_meta(edit_meta, illum, vert)
    if _edit_lighting_ok(illum, vert):
        return edited, edit_meta
    log.warning(
        "Post-edit lighting fail: ofiq=%s vert=%s — retrying edit once",
        None if illum is None else round(illum["scalar"], 1),
        None if vert is None else round(vert["delta_pct"], 1),
    )
    try:
        edited2, meta2 = retry_edit()
    except Exception as e:
        log.warning("Lighting retry edit failed (keeping first result): %s", e)
        edit_meta["lighting_retry_error"] = str(e)[:200]
        return edited, edit_meta
    illum2 = ofiq_quality.illumination_scalar(edited2)
    vert2 = _vertical_meta_from_bgr(edited2)
    _record_lighting_meta(meta2, illum2, vert2)
    meta2["lighting_retry"] = True
    if not _edit_lighting_ok(illum2, vert2):
        raise _LightingReject(
            None if illum2 is None else illum2["scalar"],
            None if illum2 is None else illum2["raw"],
            vertical=vert2,
        )
    return edited2, meta2


def _edit_lighting_error(data: bytes, e: _LightingReject) -> dict:
    """Reject before the paywall + persist to rejecteds for review."""
    metrics: dict = {
        "ofiq_illumination": {
            "scalar": round(e.scalar, 1) if e.scalar is not None else None,
            "raw": round(e.raw, 4) if e.raw is not None else None,
        }
    }
    if e.vertical is not None:
        metrics["vertical_illumination"] = {
            "delta_pct": round(e.vertical["delta_pct"], 1),
            "upper_L": round(e.vertical["upper_L"], 1),
            "lower_L": round(e.vertical["lower_L"], 1),
        }
    save_rejected(
        data,
        reason="edit_uneven_lighting",
        message=_EDIT_UNEVEN_LIGHTING_MESSAGE,
        metrics=metrics,
    )
    return {
        "ok": False,
        "stage": "edit",
        "reason": "uneven_lighting",
        "message": _EDIT_UNEVEN_LIGHTING_MESSAGE,
        "metrics": metrics,
    }


def _apply_contrast_match(edited, original_data: bytes):
    """Lift face contrast flattened by the edit toward the original upload."""
    original = _decode_image(original_data)
    if original is None:
        return edited, {"enabled": False, "factor": 1.0, "reason": "no_original"}
    return match_face_contrast(edited, original)


def _run_passport_stages(
    data: bytes,
    *,
    mime: str,
    preset: dict | None = None,
    edit_model: str | None = None,
) -> dict:
    """Gate-passed input → readiness/edit → crop → JPEGs. Raises or returns error dict."""
    preset = preset or config.resolve_doc_preset(None)
    out_w = int(preset["width"])
    out_h = int(preset["height"])
    dpi = int(preset["dpi"])
    jpeg_max = int(preset["jpeg_max_bytes"])
    readiness_meta: dict | None = None
    skipped_edit = False
    decoded = _decode_image(data)
    if decoded is not None:
        readiness = assess_readiness(decoded)
        readiness_meta = readiness.as_dict()
        log.info(
            "Readiness ready=%s reason=%s scores=%s (edit always runs)",
            readiness.ready,
            readiness.reason,
            readiness.scores,
        )

    try:
        if edit_model:
            edited, edit_meta = run_edit_stage(
                data, mime=mime, model=edit_model, allow_fallback=False
            )
        else:
            edited, edit_meta = run_edit_stage(data, mime=mime)
    except OpenRouterError as e:
        log.exception("Edit stage OpenRouter error")
        return {
            "ok": False,
            "stage": "edit",
            "message": str(e),
            "provider_status": e.status,
            "body": e.body,
        }
    except Exception as e:
        log.exception("Edit stage failed")
        return {"ok": False, "stage": "edit", "message": f"Edit failed: {e}"}

    try:
        if edit_model:
            edited, edit_meta = _ensure_edit_lighting(
                edited,
                edit_meta,
                lambda: run_edit_stage(
                    data, mime=mime, model=edit_model, allow_fallback=False
                ),
            )
        else:
            edited, edit_meta = _ensure_edit_lighting(
                edited, edit_meta, lambda: run_edit_stage(data, mime=mime)
            )
    except _LightingReject as e:
        return _edit_lighting_error(data, e)

    try:
        edited_jpeg = encode_pre_crop_jpeg(edited)
        log.info(
            "Pre-crop encoded stage=passport model=%s bytes=%s size=%sx%s",
            edit_meta.get("model"),
            len(edited_jpeg),
            edit_meta.get("width"),
            edit_meta.get("height"),
        )
    except Exception as e:
        log.warning(
            "Pre-crop encode failed stage=passport model=%s: %s",
            edit_meta.get("model"),
            e,
        )
        edited_jpeg = b""

    edited, contrast_meta = _apply_contrast_match(edited, data)
    try:
        cropped, crop_metrics, compliance = run_crop_stage(
            edited, width=out_w, height=out_h, dpi=dpi
        )
        crop_metrics = {**crop_metrics, "contrast_match": contrast_meta}
    except Exception as e:
        log.exception("Crop stage failed")
        return {"ok": False, "stage": "crop", "message": f"Crop failed: {e}"}

    jpeg = encode_jpeg(cropped, max_bytes=jpeg_max, dpi=dpi)
    print_jpeg, print_sheet = _print_payload(cropped, include_base64=False)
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
    cutout = edit_meta.get("cutout") or "riverflow"
    if cutout == "skip_edit":
        edit_stage_name = "skip_edit"
    elif cutout in ("replicate_only", "skip_second_model"):
        edit_stage_name = "replicate_only"
    elif cutout == "riverflow":
        edit_stage_name = "riverflow"
    else:
        edit_stage_name = "local_person"
    return {
        "ok": True,
        "jpeg": jpeg,
        "print_jpeg": print_jpeg,
        "print_meta": print_meta,
        "edit_meta": edit_meta,
        "edited_jpeg": edited_jpeg,
        "crop_metrics": crop_metrics,
        "compliance": compliance,
        "readiness_meta": readiness_meta,
        "skipped_edit": skipped_edit,
        "edit_stage_name": edit_stage_name,
        "preset": preset,
    }


def _scrub_provider_name(value):
    """Drop provider names from the JSON the browser receives."""
    if isinstance(value, str):
        if "riverflow" in value.lower():
            return None
        return value
    if isinstance(value, list):
        return [_scrub_provider_name(item) for item in value]
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            scrubbed = _scrub_provider_name(item)
            if scrubbed is None and isinstance(item, str):
                continue
            cleaned[key] = scrubbed
        return cleaned
    return value


def _build_process_done_payload(
    result_id: str | None,
    meta: dict,
    *,
    from_cache: bool = False,
) -> dict:
    edit_meta = meta.get("edit") or {}
    print_meta = meta.get("print_sheet") or {}
    compliance = meta.get("compliance") or {}
    readiness_meta = meta.get("readiness") or {}
    crop_metrics = meta.get("crop") or {}
    pipeline = meta.get("pipeline") or []
    resume_offer = bool(meta.get("resume_offer"))
    edit_stage = pipeline[1] if len(pipeline) > 1 else ""
    if edit_stage == "skip_edit":
        done_msg = "Фото 35×45 + лист 10×15 (4 фото)"
    else:
        done_msg = "Фото 35×45 + лист 10×15 (4 фото)"
    if resume_offer:
        done_msg += " + превью для резюме"
    if from_cache:
        done_msg += " (из кеша)"
    payload = {
        "ok": True,
        "stage": "done",
        "message": done_msg,
        "mime": meta.get("mime") or "image/jpeg",
        "doc_type": meta.get("doc_type") or config.DEFAULT_DOC_TYPE,
        "doc_label": meta.get("doc_label")
        or config.DOC_PRESETS[config.DEFAULT_DOC_TYPE]["label"],
        "clothing": meta.get("clothing") or DEFAULT_CLOTHING,
        "clothing_color": meta.get("clothing_color") or DEFAULT_CLOTHING_COLOR,
        "width": meta.get("width") or config.PASSPORT_WIDTH,
        "height": meta.get("height") or config.PASSPORT_HEIGHT,
        "dpi": meta.get("dpi") or config.PASSPORT_DPI,
        "print_sheet": print_meta,
        "pipeline": pipeline,
        "model": edit_meta.get("model"),
        "edit_backend": edit_meta.get("cutout") or config.EDIT_BACKEND,
        "edit_cutout": edit_meta.get("cutout") or config.EDIT_CUTOUT,
        "gate": meta.get("gate") or {},
        "torso": meta.get("torso") or {},
        "resume_offer": resume_offer,
        "price_resume_rub": payments_mod.resume_price_rub(),
        "readiness": readiness_meta,
        "edit": edit_meta,
        "crop": crop_metrics,
        "compliance": compliance,
        "price_rub": payments_mod.price_rub(),
        "from_cache": from_cache,
    }
    payload = _scrub_provider_name(payload)
    if result_id:
        payload["result_id"] = result_id
        payload["result_path"] = f"/result/{result_id}"
    return payload


def _preview_jpeg_from_bgr(bgr) -> bytes:
    small = _resize_max_side(bgr, PREVIEW_MAX_SIDE)
    ok, buf = cv2.imencode(
        ".jpg",
        small,
        [int(cv2.IMWRITE_JPEG_QUALITY), 72],
    )
    if not ok:
        raise RuntimeError("preview_encode_failed")
    return buf.tobytes()


def _run_preview_stages(
    data: bytes,
    *,
    mime: str,
    preset: dict | None = None,
    clothing: str = DEFAULT_CLOTHING,
    clothing_color: str = DEFAULT_CLOTHING_COLOR,
) -> dict:
    """Cheap preview only. Does not build the paid 600 dpi JPEG."""
    preset = preset or config.resolve_doc_preset(None)
    out_w = int(preset["width"])
    out_h = int(preset["height"])
    dpi = int(preset["dpi"])
    readiness_meta: dict | None = None
    decoded = _decode_image(data)
    if decoded is not None:
        readiness = assess_readiness(decoded)
        readiness_meta = readiness.as_dict()

    def _edit_once():
        return run_preview_edit(
            data, clothing=clothing, clothing_color=clothing_color
        )

    try:
        edited, edit_meta = _edit_once()
    except OpenRouterError as e:
        log.exception("Preview edit provider error")
        return {
            "ok": False,
            "stage": "edit",
            "message": str(e),
            "provider_status": e.status,
            "body": e.body,
        }
    except Exception as e:
        log.exception("Preview edit failed")
        return {"ok": False, "stage": "edit", "message": f"Edit failed: {e}"}

    try:
        edited, edit_meta = _ensure_edit_lighting(
            edited, edit_meta, _edit_once
        )
    except _LightingReject as e:
        return _edit_lighting_error(data, e)

    try:
        edited_jpeg = encode_pre_crop_jpeg(edited)
        log.info(
            "Pre-crop encoded stage=preview model=%s bytes=%s size=%sx%s",
            edit_meta.get("model"),
            len(edited_jpeg),
            edit_meta.get("width"),
            edit_meta.get("height"),
        )
    except Exception as e:
        log.warning(
            "Pre-crop encode failed stage=preview model=%s: %s",
            edit_meta.get("model"),
            e,
        )
        edited_jpeg = b""

    edited, contrast_meta = _apply_contrast_match(edited, data)
    try:
        cropped, crop_metrics, compliance = run_crop_stage(
            edited, width=out_w, height=out_h, dpi=dpi
        )
        crop_metrics = {**crop_metrics, "contrast_match": contrast_meta}
    except Exception as e:
        log.exception("Preview crop failed")
        return {"ok": False, "stage": "crop", "message": f"Crop failed: {e}"}

    preview_digital = _preview_jpeg_from_bgr(cropped)
    digital_base_jpeg = encode_jpeg(
        cropped, max_bytes=int(preset["jpeg_max_bytes"]), dpi=dpi
    )
    print_jpeg, print_sheet = _print_payload(cropped, include_base64=False)
    preview_print = make_preview_jpeg(print_jpeg)
    print_meta = {
        k: print_sheet[k]
        for k in ("width", "height", "dpi", "copies", "bytes", "size_cm", "mime", "layout")
        if k in print_sheet
    }
    return {
        "ok": True,
        "preview_digital": preview_digital,
        "preview_print": preview_print,
        "digital_base_jpeg": digital_base_jpeg,
        "print_jpeg": print_jpeg,
        "print_meta": print_meta,
        "edit_meta": edit_meta,
        "edited_jpeg": edited_jpeg,
        "crop_metrics": crop_metrics,
        "compliance": compliance,
        "readiness_meta": readiness_meta,
        "skipped_edit": False,
        "edit_stage_name": "preview",
        "preset": preset,
        "mime": mime,
    }


def _run_process_pipeline(
    data: bytes,
    *,
    filename: str | None,
    mime: str,
    doc_type: str | None = None,
    clothing: str | None = None,
    clothing_color: str | None = None,
) -> dict:
    """Sync gate → optional parallel passport+resume → save. Returns ok/error dict."""
    preset = config.resolve_doc_preset(doc_type)
    try:
        clothing_key, color_key = normalize_clothing(clothing, clothing_color)
    except ValueError:
        return {
            "ok": False,
            "stage": "input",
            "reason": "invalid_clothing",
            "message": "Выберите вариант и цвет одежды.",
        }
    data, gate = prepare_upload(data)
    if not gate.ok:
        save_rejected(
            data,
            reason=gate.reason,
            message=gate.message,
            metrics=gate.metrics,
            filename=filename,
            bisenet_overlay_png=gate.bisenet_overlay_png,
            bisenet_mask_png=gate.bisenet_mask_png,
        )
        return {
            "ok": False,
            "stage": "gate",
            "reason": gate.reason,
            "message": gate.message,
            "metrics": gate.metrics,
        }

    cached_id = process_cache_lookup(
        data, preset["doc_type"], clothing_key, color_key
    )
    if cached_id:
        cached_meta = load_meta(cached_id)
        if cached_meta:
            return _build_process_done_payload(
                cached_id,
                cached_meta,
                from_cache=True,
            )

    torso = torso_mod.assess_torso(data)
    log.info(
        "Torso check ok=%s reason=%s upsell=%s doc_type=%s clothing=%s color=%s",
        torso.ok,
        torso.reason,
        config.RESUME_UPSELL_ENABLED,
        preset["doc_type"],
        clothing_key,
        color_key,
    )
    run_suit = bool(config.RESUME_UPSELL_ENABLED and torso.ok)

    resume_jpeg: bytes | None = None
    resume_meta: dict | None = None
    resume_error: str | None = None

    preview_kwargs = dict(
        mime=mime,
        preset=preset,
        clothing=clothing_key,
        clothing_color=color_key,
    )
    if run_suit:
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_pass = pool.submit(_run_preview_stages, data, **preview_kwargs)
            fut_suit = pool.submit(run_resume_suit_edit, data, mime)
            passport = fut_pass.result()
            try:
                resume_jpeg, resume_meta = fut_suit.result()
            except Exception as e:
                log.warning("Resume suit edit failed (passport continues): %s", e)
                resume_error = str(e)[:300]
                resume_jpeg = None
                resume_meta = None
    else:
        passport = _run_preview_stages(data, **preview_kwargs)

    if not passport.get("ok"):
        return passport

    preview_digital = passport["preview_digital"]
    preview_print = passport["preview_print"]
    print_jpeg = passport.get("print_jpeg") or b""
    print_meta = passport["print_meta"]
    edit_meta = passport["edit_meta"]
    crop_metrics = passport["crop_metrics"]
    compliance = passport["compliance"]
    readiness_meta = passport["readiness_meta"]
    edit_stage_name = passport["edit_stage_name"]

    pipeline = ["gate", edit_stage_name, "crop", "print_10x15"]
    if resume_jpeg:
        pipeline.append("resume_suit")

    pair_meta = {
        "doc_type": preset["doc_type"],
        "doc_label": preset["label"],
        "clothing": clothing_key,
        "clothing_color": color_key,
        "gate": gate.metrics,
        "torso": {"ok": torso.ok, "reason": torso.reason, **torso.metrics},
        "torso_ok": torso.ok,
        "readiness": readiness_meta,
        "edit": edit_meta,
        "crop": crop_metrics,
        "compliance": compliance,
        "print_sheet": print_meta,
        "resume": resume_meta,
        "resume_error": resume_error,
        "pipeline": pipeline,
        "width": preset["width"],
        "height": preset["height"],
        "dpi": preset["dpi"],
        "mime": "image/jpeg",
    }
    archive: dict[str, bytes] = {}
    # Pop transient Replicate JPEG so meta.json / API never see raw bytes.
    replicate_jpeg = b""
    if isinstance(edit_meta, dict):
        raw = edit_meta.pop("_pre_cutout_jpeg", b"")
        if isinstance(raw, (bytes, bytearray)):
            replicate_jpeg = bytes(raw)
    if replicate_jpeg:
        archive[EDIT_REPLICATE] = replicate_jpeg
        log.info(
            "Process will archive post-replicate file=%s bytes=%s model=%s",
            EDIT_REPLICATE,
            len(replicate_jpeg),
            ((edit_meta or {}).get("pre_cutout") or {}).get("model"),
        )
    edited_jpeg = passport.get("edited_jpeg") or b""
    if edited_jpeg:
        archive[EDIT_GEMINI] = edited_jpeg
        log.info(
            "Process will archive pre-crop file=%s bytes=%s model=%s",
            EDIT_GEMINI,
            len(edited_jpeg),
            (edit_meta or {}).get("model"),
        )
    else:
        log.warning("Process missing Gemini pre-crop jpeg; pair will have no edit_gemini")
    liveportrait_jpeg = b""
    if isinstance(edit_meta, dict):
        raw_lp = edit_meta.pop("_post_pose_jpeg", b"")
        if isinstance(raw_lp, (bytes, bytearray)):
            liveportrait_jpeg = bytes(raw_lp)
    if liveportrait_jpeg:
        archive[EDIT_LIVEPORTRAIT] = liveportrait_jpeg
        log.info(
            "Process will archive post-liveportrait file=%s bytes=%s",
            EDIT_LIVEPORTRAIT,
            len(liveportrait_jpeg),
        )
    # Cropped Gemini frame (card preview) — also kept as out.jpg for compat.
    if preview_digital:
        archive[OUT_GEMINI] = preview_digital
        archive[PREVIEW_DIGITAL] = preview_digital
        log.info(
            "Process will archive crop file=%s bytes=%s",
            OUT_GEMINI,
            len(preview_digital),
        )
    if preview_print:
        archive[PREVIEW_PRINT] = preview_print
        log.info(
            "Process will archive preview_print bytes=%s",
            len(preview_print),
        )
    if print_jpeg:
        archive[PRINT] = print_jpeg
        log.info(
            "Process will archive print 10x15 bytes=%s",
            len(print_jpeg),
        )
    pair_dir = save_pair(
        data,
        preview_digital,
        filename=filename,
        meta=pair_meta,
        pre_crop_edits=archive or None,
    )
    if pair_dir is not None:
        try:
            pair_meta["source_pair"] = str(pair_dir.relative_to(Path(config.PAIRS_DIR)))
        except ValueError:
            pair_meta["source_pair"] = pair_dir.name
        log.info(
            "Process pair archived source_pair=%s has_edit_replicate=%s "
            "has_edit_gemini=%s has_out_gemini=%s has_preview_print=%s has_print=%s",
            pair_meta.get("source_pair"),
            bool(replicate_jpeg),
            bool(edited_jpeg),
            bool(preview_digital),
            bool(preview_print),
            bool(print_jpeg),
        )
    else:
        log.warning("Process pair archive skipped or failed filename=%s", filename)
    result_id = save_preview_result(
        preview_digital,
        preview_print,
        meta=pair_meta,
        resume_jpeg=resume_jpeg,
        bisenet_overlay_png=gate.bisenet_overlay_png,
        bisenet_mask_png=gate.bisenet_mask_png,
        digital_base_jpeg=passport.get("digital_base_jpeg") or None,
    )
    if result_id:
        process_cache_put(
            data, preset["doc_type"], result_id, clothing_key, color_key
        )
    doc_metrics_mod.record_doc_type(
        doc_type=preset["doc_type"],
        result_id=result_id,
        dpi=preset["dpi"],
        source="process",
    )
    done_msg = "Фото 35×45 + лист 10×15 (4 фото)"
    if resume_jpeg:
        done_msg += " + превью для резюме"
    payload = _build_process_done_payload(result_id, pair_meta)
    payload["message"] = done_msg
    return payload


@app.post("/api/process")
async def process(
    file: UploadFile = File(...),
    format: str = "json",
    doc_type: str | None = Form(None),
    clothing: str = Form(DEFAULT_CLOTHING),
    clothing_color: str = Form(DEFAULT_CLOTHING_COLOR),
):
    """RF passport / zagran: gate → edit → 35×45 crop at doc preset DPI."""
    data = await _read_upload(file)
    mime = _guess_mime(file.filename, file.content_type)
    payload = await asyncio.to_thread(
        _run_process_pipeline,
        data,
        filename=file.filename,
        mime=mime,
        doc_type=doc_type,
        clothing=clothing,
        clothing_color=clothing_color,
    )
    if not payload.get("ok"):
        if payload.get("stage") == "gate":
            return JSONResponse(payload)
        status = 502
        detail = payload.get("message") or "Process failed"
        if payload.get("provider_status") is not None:
            raise HTTPException(
                status_code=status,
                detail={
                    "message": detail,
                    "provider_status": payload.get("provider_status"),
                    "body": payload.get("body"),
                },
            )
        raise HTTPException(status_code=status, detail=detail)

    if format in ("jpeg", "print"):
        raise HTTPException(
            status_code=403,
            detail={
                "message": "Прямое скачивание отключено. Откройте страницу результата и оплатите.",
                "result_id": payload.get("result_id"),
                "result_path": payload.get("result_path"),
            },
        )
    return JSONResponse(payload)


@app.post("/api/process/stream")
async def process_stream(
    file: UploadFile = File(...),
    doc_type: str | None = Form(None),
    clothing: str = Form(DEFAULT_CLOTHING),
    clothing_color: str = Form(DEFAULT_CLOTHING_COLOR),
):
    """Same pipeline as /api/process, but SSE progress every ~4s until done/error."""
    data = await _read_upload(file)
    mime = _guess_mime(file.filename, file.content_type)
    filename = file.filename

    async def work():
        return await asyncio.to_thread(
            _run_process_pipeline,
            data,
            filename=filename,
            mime=mime,
            doc_type=doc_type,
            clothing=clothing,
            clothing_color=clothing_color,
        )

    async def events():
        async for frame in progress_events_mod.iter_process_sse(
            work=work,
            interval_sec=progress_events_mod.PROGRESS_INTERVAL_SEC,
        ):
            yield frame

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/result/{result_id}")
def get_result(result_id: str):
    if not is_valid_result_id(result_id):
        raise HTTPException(status_code=404, detail="Result not found")
    meta = load_meta(result_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Result not found")
    if meta.get("paid"):
        from . import full_render

        full_render.ensure_started(result_id, retry_error=True)
        meta = load_meta(result_id) or meta
    return _result_public_payload(result_id, meta)


@app.post("/api/result/{result_id}/pay")
def pay_result(result_id: str):
    if not is_valid_result_id(result_id):
        raise HTTPException(status_code=404, detail="Result not found")
    try:
        return payments_mod.create_checkout(result_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Result not found") from None
    except TochkaError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    except ValueError:
        raise HTTPException(status_code=404, detail="Result not found") from None


@app.post("/api/result/{result_id}/pay-resume")
def pay_resume_result(result_id: str):
    if not is_valid_result_id(result_id):
        raise HTTPException(status_code=404, detail="Result not found")
    try:
        return payments_mod.create_checkout_resume(result_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Result not found") from None
    except TochkaError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    except ValueError as e:
        detail = str(e)
        if "resume offer" in detail:
            raise HTTPException(status_code=404, detail="Resume offer not available") from e
        raise HTTPException(status_code=404, detail="Result not found") from e


@app.get("/api/result/{result_id}/payment-status")
def payment_status(result_id: str):
    if not is_valid_result_id(result_id):
        raise HTTPException(status_code=404, detail="Result not found")
    meta = load_meta(result_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Result not found")
    paid_before = bool(meta.get("paid"))
    paid_resume_before = bool(meta.get("paid_resume"))
    payments_mod.sync_pending_for_result(result_id)
    meta = load_meta(result_id) or meta
    paid_after = bool(meta.get("paid"))
    paid_resume_after = bool(meta.get("paid_resume"))
    if paid_after != paid_before or paid_resume_after != paid_resume_before:
        log.info(
            "payment event=status_poll_flip result_id=%s paid=%s→%s paid_resume=%s→%s",
            result_id,
            paid_before,
            paid_after,
            paid_resume_before,
            paid_resume_after,
        )
    if paid_after:
        from . import full_render

        full_render.ensure_started(result_id, retry_error=False)
        meta = load_meta(result_id) or meta
    return _result_public_payload(result_id, meta)


@app.post("/api/payments/tochka/webhook")
async def tochka_webhook(request: Request):
    raw = (await request.body()).decode("utf-8", errors="replace")
    signature = request.headers.get("x-signature") or request.headers.get(
        "X-Signature"
    )
    content_type = request.headers.get("content-type", "")
    log.info(
        "payment event=webhook_received bytes=%s content_type=%s has_signature=%s",
        len(raw),
        content_type,
        bool(signature),
    )
    # Always ACK 200 so Tochka does not retry forever on our processing bugs.
    try:
        result = payments_mod.handle_webhook(raw, signature)
    except Exception as e:
        log.exception("payment event=webhook_handler_error error=%s", e)
        result = {"ok": True, "error": "internal"}
    log.info("payment event=webhook_result %s", result)
    return result


@app.get("/pay/success")
def pay_success(result_id: str = ""):
    if is_valid_result_id(result_id):
        return RedirectResponse(url=f"/result/{result_id}?paid=1", status_code=302)
    return RedirectResponse(url="/", status_code=302)


@app.get("/pay/fail")
def pay_fail(result_id: str = ""):
    if is_valid_result_id(result_id):
        return RedirectResponse(url=f"/result/{result_id}?paid=0", status_code=302)
    return RedirectResponse(url="/", status_code=302)


@app.get("/api/result/{result_id}/preview_digital.jpg")
def get_result_preview_digital(result_id: str):
    data = load_file(result_id, "preview_digital.jpg")
    if not data:
        raise HTTPException(status_code=404, detail="Result not found")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/result/{result_id}/preview_print.jpg")
def get_result_preview_print(result_id: str):
    data = load_file(result_id, "preview_print.jpg")
    if not data:
        raise HTTPException(status_code=404, detail="Result not found")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/result/{result_id}/preview_resume.jpg")
def get_result_preview_resume(result_id: str):
    data = load_file(result_id, "preview_resume.jpg")
    if not data:
        raise HTTPException(status_code=404, detail="Result not found")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/result/{result_id}/view_digital.jpg")
def get_result_view_digital(result_id: str):
    data = load_file(result_id, "view_digital.jpg")
    if not data:
        raise HTTPException(status_code=404, detail="Result not found")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/result/{result_id}/digital.jpg")
def get_result_digital(result_id: str):
    _require_paid(result_id)
    data = load_file(result_id, "digital.jpg")
    if not data:
        raise HTTPException(status_code=404, detail="Result not found")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/result/{result_id}/print.jpg")
def get_result_print(result_id: str):
    _require_paid(result_id)
    data = load_file(result_id, "print.jpg")
    if not data:
        raise HTTPException(status_code=404, detail="Result not found")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/result/{result_id}/digital_riverflow.jpg")
def get_result_digital_riverflow(result_id: str):
    _require_paid(result_id)
    data = load_file(result_id, "digital_riverflow.jpg")
    if not data:
        raise HTTPException(status_code=404, detail="Result not found")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/result/{result_id}/print_riverflow.jpg")
def get_result_print_riverflow(result_id: str):
    _require_paid(result_id)
    data = load_file(result_id, "print_riverflow.jpg")
    if not data:
        raise HTTPException(status_code=404, detail="Result not found")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/result/{result_id}/digital_gemini.jpg")
def get_result_digital_gemini(result_id: str):
    _require_paid(result_id)
    data = load_file(result_id, "digital_gemini.jpg")
    if not data:
        raise HTTPException(status_code=404, detail="Result not found")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/result/{result_id}/print_gemini.jpg")
def get_result_print_gemini(result_id: str):
    _require_paid(result_id)
    data = load_file(result_id, "print_gemini.jpg")
    if not data:
        raise HTTPException(status_code=404, detail="Result not found")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/result/{result_id}/preview_digital_riverflow.jpg")
def get_result_preview_digital_riverflow(result_id: str):
    data = load_file(result_id, "preview_digital_riverflow.jpg")
    if not data:
        raise HTTPException(status_code=404, detail="Result not found")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/result/{result_id}/preview_print_riverflow.jpg")
def get_result_preview_print_riverflow(result_id: str):
    data = load_file(result_id, "preview_print_riverflow.jpg")
    if not data:
        raise HTTPException(status_code=404, detail="Result not found")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/result/{result_id}/preview_digital_gemini.jpg")
def get_result_preview_digital_gemini(result_id: str):
    data = load_file(result_id, "preview_digital_gemini.jpg")
    if not data:
        raise HTTPException(status_code=404, detail="Result not found")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/result/{result_id}/preview_print_gemini.jpg")
def get_result_preview_print_gemini(result_id: str):
    data = load_file(result_id, "preview_print_gemini.jpg")
    if not data:
        raise HTTPException(status_code=404, detail="Result not found")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/result/{result_id}/resume.jpg")
def get_result_resume(result_id: str):
    _require_paid_resume(result_id)
    data = load_file(result_id, "resume.jpg")
    if not data:
        raise HTTPException(status_code=404, detail="Result not found")
    return Response(content=data, media_type="image/jpeg")


class BrightnessBody(BaseModel):
    brightness: float = Field(..., ge=0.7, le=1.35)


@app.post("/api/result/{result_id}/brightness")
def set_result_brightness(result_id: str, payload: BrightnessBody):
    meta0 = load_meta(result_id) if is_valid_result_id(result_id) else None
    if not meta0:
        raise HTTPException(status_code=404, detail="Result not found")
    from . import full_render

    if full_render.public_status(result_id, meta0) == "pending":
        raise HTTPException(
            status_code=409,
            detail="Full-size render is in progress; try changing brightness again in a moment",
        )
    try:
        meta = results_mod.rebake_brightness(result_id, payload.brightness)
    except FileNotFoundError:
        raise HTTPException(
            status_code=409,
            detail="digital_base.jpg missing; brightness cannot be changed for this result",
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    results_mod.mirror_result_into_pair(result_id, meta=meta)
    return _result_public_payload(result_id, meta)


class AdjustBody(BaseModel):
    brightness: float = Field(..., ge=0.7, le=1.35)
    contrast: float = Field(..., ge=0.7, le=1.35)
    # Optional so older landing builds keep working during rolling deploy.
    saturation: float = Field(DEFAULT_SATURATION, ge=0.7, le=1.35)


@app.post("/api/result/{result_id}/adjust")
def set_result_adjust(result_id: str, payload: AdjustBody):
    meta0 = load_meta(result_id) if is_valid_result_id(result_id) else None
    if not meta0:
        raise HTTPException(status_code=404, detail="Result not found")
    from . import full_render

    if full_render.public_status(result_id, meta0) == "pending":
        raise HTTPException(
            status_code=409,
            detail="Full-size render is in progress; try again in a moment",
        )
    try:
        meta = results_mod.rebake_adjust(
            result_id,
            payload.brightness,
            payload.contrast,
            payload.saturation,
        )
    except FileNotFoundError:
        raise HTTPException(
            status_code=409,
            detail="digital_base.jpg missing; adjust cannot be applied for this result",
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    results_mod.mirror_result_into_pair(result_id, meta=meta)
    return _result_public_payload(result_id, meta)


class ResultEmailBody(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)


def _client_ip(request: Request) -> str:
    ip = request.client.host if request.client else "unknown"
    xff = request.headers.get("x-forwarded-for")
    if xff:
        ip = xff.split(",")[0].strip() or ip
    return ip


@app.post("/api/result/{result_id}/email")
async def email_result(result_id: str, body: ResultEmailBody, request: Request):
    """Send the two full JPEGs once the paid frame is ready."""
    _require_paid(result_id)
    from . import full_render

    status = await asyncio.to_thread(full_render.wait_until_ready, result_id)
    if status != "ready":
        if status == "error":
            detail = "Не удалось собрать фото. Обновите страницу и попробуйте ещё раз."
        else:
            detail = "Фото ещё готовится. Попробуйте отправить через минуту."
        raise HTTPException(status_code=502, detail=detail)
    digital = load_file(result_id, "digital.jpg") or load_file(
        result_id, "digital_riverflow.jpg"
    )
    print_jpeg = load_file(result_id, "print.jpg") or load_file(
        result_id, "print_riverflow.jpg"
    )
    if not digital or not print_jpeg:
        raise HTTPException(status_code=404, detail="Result not found")
    try:
        result_email_mod.check_rate_limit(_client_ip(request))
        email_n = result_email_mod.validate_email(body.email)
        msg = result_email_mod.build_result_email(
            email=email_n,
            result_id=result_id,
            digital_jpeg=digital,
            print_jpeg=print_jpeg,
        )
        await asyncio.to_thread(result_email_mod.send_result_email, msg)
    except result_email_mod.FeedbackRateLimitError as e:
        raise HTTPException(status_code=429, detail=e.detail) from e
    except result_email_mod.FeedbackValidationError as e:
        raise HTTPException(status_code=e.status_code, detail=e.detail) from e
    except result_email_mod.FeedbackConfigError as e:
        raise HTTPException(status_code=503, detail=e.detail) from e
    except result_email_mod.FeedbackSmtpError as e:
        raise HTTPException(status_code=502, detail=e.detail) from e
    return {"ok": True, "email": email_n, "result_id": result_id}


@app.post("/api/feedback")
async def post_feedback(
    request: Request,
    email: str = Form(...),
    full_name: str = Form(...),
    gosuslugi_error: str = Form(...),
    message: str = Form(...),
    photo: UploadFile = File(...),
):
    ip = _client_ip(request)
    ua = request.headers.get("user-agent", "")
    try:
        feedback_mod.check_rate_limit(ip)
        email_n = feedback_mod.validate_email(email)
        full_name_n = feedback_mod.validate_full_name(full_name)
        gosuslugi_error_n = feedback_mod.validate_gosuslugi_error(gosuslugi_error)
        message_n = feedback_mod.validate_message(message)
        raw = await photo.read()
        photo_n = feedback_mod.validate_photo(
            photo.filename,
            photo.content_type,
            raw,
        )
        msg = feedback_mod.build_feedback_email(
            email=email_n,
            full_name=full_name_n,
            gosuslugi_error=gosuslugi_error_n,
            message=message_n,
            client_ip=ip,
            user_agent=ua,
            photo=photo_n,
        )
        await asyncio.to_thread(feedback_mod.send_feedback_email, msg)
    except feedback_mod.FeedbackRateLimitError as e:
        raise HTTPException(status_code=429, detail=e.detail) from e
    except feedback_mod.FeedbackValidationError as e:
        raise HTTPException(status_code=e.status_code, detail=e.detail) from e
    except feedback_mod.FeedbackConfigError as e:
        raise HTTPException(status_code=503, detail=e.detail) from e
    except feedback_mod.FeedbackSmtpError as e:
        raise HTTPException(status_code=502, detail=e.detail) from e
    return {"ok": True}


@app.get("/api/feedback")
def feedback_info():
    return {
        "endpoint": "/api/feedback",
        "method": "POST",
        "fields": {
            "email": "required, reply-to",
            "full_name": "required, Имя Отчество Ф. (e.g. Иван Сергеевич П.)",
            "gosuslugi_error": "required, текст ошибки с Госуслуг",
            "message": "required, 10–4000 chars",
            "photo": "required, JPEG/PNG/WebP ≤5MB",
        },
        "to": config.FEEDBACK_TO,
    }


@app.get("/api/process")
@app.get("/api/edit")
@app.get("/api/crop")
def process_info():
    return {
        "pipeline": [
            "1. gate — face/pose/blur",
            "2. openrouter_bg — white bg + shoulders (face forbidden)",
            "3. face_protect — MediaPipe no-retouch face zone from original",
            "4. crop — roll-correct + 35×45 @600dpi (FMS §34.3)",
            "5. print_sheet — 10×15 cm @300dpi with 4 copies",
        ],
        "endpoints": {
            "/api/process": "digital 35×45 + print 10×15 (JSON)",
            "/api/process/stream": "same pipeline + SSE progress every 4s",
            "/api/edit": "white-bg edit only",
            "/api/crop": "crop + print sheet",
            "/api/feedback": "contact form → SMTP email",
            "/api/result/{id}/email": "POST {email} → send paid JPEGs",
            "/api/result/{id}/pay-resume": "Tochka checkout for resume suit (300 ₽)",
        },
        "passport": {
            "size_mm": [35, 45],
            "dpi": config.PASSPORT_DPI,
            "pixels": [config.PASSPORT_WIDTH, config.PASSPORT_HEIGHT],
            "face_ratio": config.crop_face_ratio_aim(),
            "face_ratio_documented": config.PASSPORT_FACE_RATIO,
            "face_size_experiment": config.FACE_SIZE_EXPERIMENT,
            "head_height_mm": [
                config.HEAD_HEIGHT_MM_MIN,
                config.HEAD_HEIGHT_MM_MAX,
            ],
            "jpeg_max_bytes": config.JPEG_MAX_BYTES,
            "source": "https://rg.ru/documents/2011/08/22/pasport-dok.html",
        },
        "print_sheet": {
            "size_cm": [10, 15],
            "dpi": 300,
            "copies": 4,
            "layout": "2x2",
        },
        "edit_backend": config.EDIT_BACKEND,
        "edit_cutout": config.EDIT_CUTOUT,
        "openrouter_model": config.OPENROUTER_IMAGE_MODEL,
        "openrouter_configured": bool(config.OPENROUTER_API_KEY),
        "output": "json with result_id; download after POST /api/result/{id}/pay",
        "payments": {
            "provider": "tochka",
            "price_rub": payments_mod.price_rub(),
            "pay": "POST /api/result/{id}/pay",
            "webhook": "POST /api/payments/tochka/webhook",
            "email": "POST /api/result/{id}/email after paid",
        },
    }
