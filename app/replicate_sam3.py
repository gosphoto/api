"""Beard and mustache masks via Replicate SAM 3 (vufinder/sam3)."""

from __future__ import annotations

import base64
import json
import logging
import time
from typing import Any

import cv2
import httpx
import numpy as np

from . import config

log = logging.getLogger("gosphoto-gate")

_USER_AGENT = "gosphoto-gate/1.0 (+https://gosphoto.ru)"
_PROMPTS = ('{"text": "beard"}', '{"text": "mustache"}')


class ReplicateSam3Error(RuntimeError):
    """SAM 3 beard mask failed; callers keep the original lighting reject."""

    def __init__(self, message: str, *, status: int | None = None, body: Any = None):
        super().__init__(message)
        self.status = status
        self.body = body


def _headers(*, content_type: str | None = None, prefer_wait: int | None = None) -> dict[str, str]:
    token = config.REPLICATE_API_TOKEN
    if not token:
        raise ReplicateSam3Error("REPLICATE_API_TOKEN is not configured")
    headers = {
        "Authorization": f"Bearer {token}",
        "User-Agent": _USER_AGENT,
    }
    if content_type:
        headers["Content-Type"] = content_type
    if prefer_wait is not None:
        headers["Prefer"] = f"wait={int(prefer_wait)}"
    return headers


def mask_from_prompt_json(
    payload: dict[str, Any] | list[Any],
    height: int,
    width: int,
    *,
    min_score: float = 0.5,
) -> np.ndarray | None:
    """Decode one vufinder/sam3 prompt JSON into a boolean HxW mask.

    The wrapper returns masks as a nested list shaped (1, H, W) of 0/1.
    Scores below min_score are ignored. None means this prompt found nothing.
    """
    if not isinstance(payload, dict):
        return None
    masks = payload.get("masks") or []
    scores = payload.get("scores") or []
    if not masks:
        return None
    best = 0
    if scores:
        best = max(range(len(scores)), key=lambda i: float(scores[i]))
        if float(scores[best]) < float(min_score):
            return None
    if best >= len(masks):
        return None
    arr = np.asarray(masks[best])
    while arr.ndim > 2:
        arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return None
    mask = arr.astype(bool)
    if mask.shape != (height, width):
        mask = (
            cv2.resize(
                mask.astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
    if not bool(mask.any()):
        return None
    return mask


def _download_json(client: httpx.Client, url: str) -> dict[str, Any]:
    resp = client.get(url, headers={"User-Agent": _USER_AGENT}, follow_redirects=True)
    if resp.status_code >= 400:
        raise ReplicateSam3Error(
            f"SAM 3 result download HTTP {resp.status_code}",
            status=resp.status_code,
            body=resp.text[:300],
        )
    try:
        data = resp.json()
    except json.JSONDecodeError as exc:
        raise ReplicateSam3Error("SAM 3 result is not JSON") from exc
    if not isinstance(data, dict):
        raise ReplicateSam3Error("SAM 3 result JSON is not an object")
    return data


def segment_facial_hair(bgr: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Return a boolean beard|mustache mask aligned to bgr, plus timing meta.

    Raises ReplicateSam3Error on timeout, HTTP failure, or an empty mask.
    """
    if bgr is None or bgr.size == 0:
        raise ReplicateSam3Error("empty image")
    version = (config.REPLICATE_SAM3_VERSION or "").strip()
    if not version:
        raise ReplicateSam3Error("REPLICATE_SAM3_VERSION is not configured")
    timeout = float(config.GATE_BEARD_SAM3_TIMEOUT_SEC)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise ReplicateSam3Error("JPEG encode failed")
    data_uri = "data:image/jpeg;base64," + base64.b64encode(bytes(buf)).decode("ascii")
    payload = {
        "version": version,
        "input": {
            "image": data_uri,
            "prompts": list(_PROMPTS),
            "visualize": False,
            "split_output": True,
            "confidence_threshold": 0.5,
        },
    }
    height, width = bgr.shape[:2]
    t0 = time.monotonic()
    deadline = t0 + timeout
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(
            f"{config.REPLICATE_API_BASE}/predictions",
            headers=_headers(content_type="application/json", prefer_wait=min(15, int(timeout))),
            json=payload,
        )
        if resp.status_code >= 400:
            raise ReplicateSam3Error(
                f"SAM 3 HTTP {resp.status_code}",
                status=resp.status_code,
                body=resp.text[:400],
            )
        pred = resp.json()
        poll_url = ((pred.get("urls") or {}).get("get") or "").strip()
        while pred.get("status") in ("starting", "processing"):
            if time.monotonic() >= deadline:
                raise ReplicateSam3Error("SAM 3 timed out")
            if not poll_url:
                raise ReplicateSam3Error("SAM 3 prediction missing poll URL")
            time.sleep(0.4)
            poll = client.get(poll_url, headers=_headers())
            if poll.status_code >= 400:
                raise ReplicateSam3Error(
                    f"SAM 3 poll HTTP {poll.status_code}",
                    status=poll.status_code,
                )
            pred = poll.json()
        if pred.get("status") != "succeeded":
            raise ReplicateSam3Error(
                f"SAM 3 status={pred.get('status')} error={pred.get('error')}"
            )
        output = pred.get("output") or {}
        urls = output.get("results") if isinstance(output, dict) else None
        if not isinstance(urls, list) or not urls:
            raise ReplicateSam3Error("SAM 3 returned no result JSON", body=output)

        union = np.zeros((height, width), dtype=bool)
        scores: list[float | None] = []
        for url in urls:
            if time.monotonic() >= deadline:
                raise ReplicateSam3Error("SAM 3 timed out")
            if not isinstance(url, str) or not url.startswith("http"):
                continue
            prompt = _download_json(client, url)
            raw_scores = prompt.get("scores") or []
            scores.append(float(raw_scores[0]) if raw_scores else None)
            part = mask_from_prompt_json(prompt, height, width)
            if part is not None:
                union |= part

    if not bool(union.any()):
        raise ReplicateSam3Error("SAM 3 returned an empty beard mask")
    meta = {
        "model": "vufinder/sam3",
        "version": version,
        "prediction_id": pred.get("id"),
        "scores": scores,
        "mask_frac": round(float(union.mean()), 4),
        "elapsed_sec": round(time.monotonic() - t0, 3),
    }
    log.info(
        "SAM 3 facial hair mask ok pred=%s frac=%s elapsed=%s",
        meta["prediction_id"],
        meta["mask_frac"],
        meta["elapsed_sec"],
    )
    return union, meta


def mask_png_bytes(mask: np.ndarray) -> bytes | None:
    if mask is None or mask.size == 0:
        return None
    ok, buf = cv2.imencode(".png", (mask.astype(np.uint8) * 255))
    if not ok:
        return None
    return bytes(buf)
