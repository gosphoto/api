"""Hosted background removal via Replicate (default: 851-labs/background-remover)."""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Callable

import httpx

from . import config

log = logging.getLogger("gosphoto-gate")

# Cloudflare blocks Python-urllib UA; keep a browser-like client string.
_USER_AGENT = "gosphoto-gate/1.0 (+https://gosphoto.ru)"

_DEFAULT_MODEL = "851-labs/background-remover"
_THROTTLE_RESET_RE = re.compile(
    r"resets?\s+in\s+~?\s*(\d+(?:\.\d+)?)\s*s", re.IGNORECASE
)


class ReplicateBgError(RuntimeError):
    """Replicate cutout failed; callers may fail-open."""

    def __init__(self, message: str, *, status: int | None = None, body: Any = None):
        super().__init__(message)
        self.status = status
        self.body = body


def _headers(*, content_type: str | None = None) -> dict[str, str]:
    token = config.REPLICATE_API_TOKEN
    if not token:
        raise ReplicateBgError("REPLICATE_API_TOKEN is not configured")
    h = {
        "Authorization": f"Bearer {token}",
        "User-Agent": _USER_AGENT,
    }
    if content_type:
        h["Content-Type"] = content_type
    return h


def _model_slug() -> str:
    slug = (config.REPLICATE_BG_MODEL or _DEFAULT_MODEL).strip()
    if "/" not in slug:
        raise ReplicateBgError(f"invalid REPLICATE_BG_MODEL: {slug!r}")
    return slug


def _prediction_input(image_url: str) -> dict[str, Any]:
    """Build model-specific prediction input.

    BiRefNet (men1scus/birefnet): image + resolution.
    Legacy 851-labs/background-remover: rgba PNG soft matte.
    """
    slug = _model_slug().lower()
    if "birefnet" in slug:
        resolution = (getattr(config, "REPLICATE_BG_RESOLUTION", "") or "1024x1024").strip()
        if "x" not in resolution:
            resolution = "1024x1024"
        return {"image": image_url, "resolution": resolution}
    return {
        "image": image_url,
        "format": "png",
        "background_type": "rgba",
        "threshold": 0,
        "reverse": False,
    }


def _safe_body(resp: httpx.Response) -> Any:
    try:
        return resp.json()
    except Exception:
        return resp.text[:500]


def _throttle_detail(body: Any) -> str:
    if isinstance(body, dict):
        detail = body.get("detail") or body.get("error") or ""
        return str(detail)[:240]
    return str(body)[:240]


def _retry_after_seconds(resp: httpx.Response, *, attempt: int) -> float:
    """Seconds to sleep after a 429. Prefer Retry-After / body, else backoff."""
    max_wait = float(getattr(config, "REPLICATE_429_MAX_WAIT_SEC", 60) or 60)
    header = (resp.headers.get("Retry-After") or "").strip()
    if header.isdigit():
        return min(float(header), max_wait)
    body = _safe_body(resp)
    if isinstance(body, dict):
        raw = body.get("retry_after")
        if isinstance(raw, (int, float)) and raw > 0:
            return min(float(raw), max_wait)
        if isinstance(raw, str) and raw.strip().isdigit():
            return min(float(raw.strip()), max_wait)
        detail = str(body.get("detail") or "")
        m = _THROTTLE_RESET_RE.search(detail)
        if m:
            return min(float(m.group(1)), max_wait)
    base = float(getattr(config, "REPLICATE_429_BASE_WAIT_SEC", 2) or 2)
    return min(base * (2 ** max(0, attempt - 1)), max_wait)


def _request_with_429_retry(
    do_request: Callable[[], httpx.Response],
    *,
    op: str,
    counter: dict[str, int] | None = None,
) -> httpx.Response:
    """Run ``do_request``; on HTTP 429 sleep and retry up to max attempts."""
    max_attempts = max(1, int(getattr(config, "REPLICATE_429_MAX_ATTEMPTS", 5) or 5))
    last: httpx.Response | None = None
    for attempt in range(1, max_attempts + 1):
        resp = do_request()
        last = resp
        if resp.status_code != 429:
            if attempt > 1:
                log.info(
                    "Replicate recovered after 429 op=%s attempts=%s status=%s",
                    op,
                    attempt,
                    resp.status_code,
                )
            return resp
        body = _safe_body(resp)
        detail = _throttle_detail(body)
        if counter is not None:
            counter["retries_429"] = int(counter.get("retries_429") or 0) + 1
        if attempt >= max_attempts:
            log.error(
                "Replicate 429 exhausted op=%s attempts=%s/%s detail=%s body=%s",
                op,
                attempt,
                max_attempts,
                detail,
                body,
            )
            return resp
        delay = _retry_after_seconds(resp, attempt=attempt)
        log.warning(
            "Replicate 429 op=%s attempt=%s/%s sleep=%.1fs "
            "retry_after_hdr=%s detail=%s",
            op,
            attempt,
            max_attempts,
            delay,
            (resp.headers.get("Retry-After") or "")[:32],
            detail,
        )
        time.sleep(delay)
    assert last is not None
    return last


def _raise_http(op: str, resp: httpx.Response) -> None:
    raise ReplicateBgError(
        f"Replicate {op} failed ({resp.status_code})",
        status=resp.status_code,
        body=_safe_body(resp),
    )


def resolve_version(client: httpx.Client) -> str:
    pinned = (config.REPLICATE_BG_VERSION or "").strip()
    if pinned:
        return pinned
    slug = _model_slug()
    url = f"{config.REPLICATE_API_BASE}/models/{slug}"
    resp = _request_with_429_retry(
        lambda: client.get(url, headers=_headers()),
        op="model_lookup",
    )
    if resp.status_code >= 400:
        _raise_http("model lookup", resp)
    data = resp.json()
    version = ((data.get("latest_version") or {}).get("id") or "").strip()
    if not version:
        raise ReplicateBgError("Replicate model has no latest_version.id")
    return version


def upload_image(
    client: httpx.Client,
    image_bytes: bytes,
    *,
    filename: str = "in.jpg",
    counter: dict[str, int] | None = None,
) -> str:
    """Upload bytes via Files API; return the authenticated get URL."""
    url = f"{config.REPLICATE_API_BASE}/files"

    def _post() -> httpx.Response:
        files = {"content": (filename, image_bytes, "image/jpeg")}
        return client.post(url, headers=_headers(), files=files)

    resp = _request_with_429_retry(_post, op="file_upload", counter=counter)
    if resp.status_code >= 400:
        _raise_http("file upload", resp)
    data = resp.json()
    get_url = ((data.get("urls") or {}).get("get") or "").strip()
    if not get_url:
        raise ReplicateBgError("Replicate file upload missing urls.get")
    return get_url


def create_prediction(
    client: httpx.Client,
    *,
    version: str,
    image_url: str,
    counter: dict[str, int] | None = None,
) -> dict[str, Any]:
    url = f"{config.REPLICATE_API_BASE}/predictions"
    payload = {
        "version": version,
        "input": _prediction_input(image_url),
    }

    def _post() -> httpx.Response:
        return client.post(
            url,
            headers=_headers(content_type="application/json"),
            json=payload,
        )

    resp = _request_with_429_retry(_post, op="prediction_create", counter=counter)
    if resp.status_code >= 400:
        _raise_http("prediction create", resp)
    return resp.json()


def wait_prediction(
    client: httpx.Client,
    prediction_id: str,
    *,
    counter: dict[str, int] | None = None,
) -> dict[str, Any]:
    url = f"{config.REPLICATE_API_BASE}/predictions/{prediction_id}"
    deadline = time.monotonic() + float(config.REPLICATE_TIMEOUT_SEC)
    interval = max(0.2, float(config.REPLICATE_POLL_INTERVAL_SEC))
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = _request_with_429_retry(
            lambda: client.get(url, headers=_headers()),
            op="prediction_poll",
            counter=counter,
        )
        if resp.status_code >= 400:
            _raise_http("prediction poll", resp)
        last = resp.json()
        status = (last.get("status") or "").strip()
        if status in ("succeeded", "failed", "canceled"):
            return last
        time.sleep(interval)
    raise ReplicateBgError(
        f"Replicate prediction timed out after {config.REPLICATE_TIMEOUT_SEC}s",
        body=last or None,
    )


def _output_url(pred: dict[str, Any]) -> str:
    out = pred.get("output")
    if isinstance(out, str) and out.startswith("http"):
        return out
    if isinstance(out, list):
        for item in out:
            if isinstance(item, str) and item.startswith("http"):
                return item
    if isinstance(out, dict):
        for item in out.values():
            if isinstance(item, str) and item.startswith("http"):
                return item
    raise ReplicateBgError("Replicate prediction missing output URL", body=pred)


def download_bytes(
    client: httpx.Client,
    url: str,
    *,
    counter: dict[str, int] | None = None,
) -> bytes:
    resp = _request_with_429_retry(
        lambda: client.get(
            url, headers={"User-Agent": _USER_AGENT}, follow_redirects=True
        ),
        op="output_download",
        counter=counter,
    )
    if resp.status_code >= 400:
        raise ReplicateBgError(
            f"Replicate output download failed ({resp.status_code})",
            status=resp.status_code,
            body=resp.text[:500],
        )
    data = resp.content
    if not data:
        raise ReplicateBgError("Replicate output download empty")
    return data


def remove_background(image_bytes: bytes, *, mime: str = "image/jpeg") -> tuple[bytes, dict[str, Any]]:
    """Return PNG RGBA cutout bytes and timing/meta.

    Raises ReplicateBgError on failure.
    """
    if not image_bytes:
        raise ReplicateBgError("empty image_bytes")
    timeout = httpx.Timeout(float(config.REPLICATE_TIMEOUT_SEC))
    meta: dict[str, Any] = {
        "model": _model_slug(),
        "applied": False,
        "retries_429": 0,
    }
    with httpx.Client(timeout=timeout) as client:
        version = resolve_version(client)
        meta["version"] = version
        filename = (
            "in.jpg"
            if "jpeg" in (mime or "").lower() or "jpg" in (mime or "").lower()
            else "in.png"
        )
        image_url = upload_image(
            client, image_bytes, filename=filename, counter=meta
        )
        pred = create_prediction(
            client, version=version, image_url=image_url, counter=meta
        )
        pred_id = (pred.get("id") or "").strip()
        if not pred_id:
            raise ReplicateBgError("Replicate prediction missing id", body=pred)
        meta["prediction_id"] = pred_id
        if (pred.get("status") or "") != "succeeded":
            pred = wait_prediction(client, pred_id, counter=meta)
        status = (pred.get("status") or "").strip()
        if status != "succeeded":
            raise ReplicateBgError(
                f"Replicate prediction {status or 'unknown'}: {pred.get('error')}",
                body=pred,
            )
        metrics = pred.get("metrics") or {}
        if isinstance(metrics, dict):
            meta["predict_time"] = metrics.get("predict_time")
            meta["total_time"] = metrics.get("total_time")
        out_url = _output_url(pred)
        meta["output_url"] = out_url
        png = download_bytes(client, out_url, counter=meta)
    meta["applied"] = True
    meta["ok"] = True
    log.info(
        "Replicate cutout ok model=%s pred=%s predict_time=%s bytes=%s retries_429=%s",
        meta.get("model"),
        meta.get("prediction_id"),
        meta.get("predict_time"),
        len(png),
        meta.get("retries_429") or 0,
    )
    return png, meta
