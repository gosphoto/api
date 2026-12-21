"""Hosted 3D head-pose leveling via Replicate (fofr/expression-editor / LivePortrait)."""

from __future__ import annotations

import base64
import logging
import time
from typing import Any

import httpx

from . import config

log = logging.getLogger("gosphoto-gate")

_USER_AGENT = "gosphoto-gate/1.0 (+https://gosphoto.ru)"
_PREDICTIONS_URL = "https://api.replicate.com/v1/predictions"


class ReplicatePoseError(RuntimeError):
    """Replicate head-pose fix failed; callers fail-open."""

    def __init__(self, message: str, *, status: int | None = None, body: Any = None):
        super().__init__(message)
        self.status = status
        self.body = body


def _headers(*, prefer_wait: int | None = None) -> dict[str, str]:
    token = config.REPLICATE_API_TOKEN
    if not token:
        raise ReplicatePoseError("REPLICATE_API_TOKEN is not configured")
    h = {
        "Authorization": f"Bearer {token}",
        "User-Agent": _USER_AGENT,
        "Content-Type": "application/json",
    }
    if prefer_wait is not None:
        h["Prefer"] = f"wait={int(prefer_wait)}"
    return h


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, float(value)))


def fix_head_pose(
    jpeg_bytes: bytes,
    *,
    rotate_pitch: float = 0.0,
    rotate_yaw: float = 0.0,
    crop_factor: float = 2.0,
    timeout_sec: float | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Call fofr/expression-editor to level head pitch/yaw. Returns (jpeg_bytes, meta)."""
    timeout = float(
        timeout_sec if timeout_sec is not None else config.POSE_FIX_TIMEOUT_SEC
    )
    max_corr = float(config.POSE_FIX_MAX_CORRECTION_DEG)
    pitch_arg = round(_clamp(rotate_pitch, max_corr), 2)
    yaw_arg = round(_clamp(rotate_yaw, max_corr), 2)
    version = (config.REPLICATE_POSE_VERSION or "").strip()
    if not version:
        raise ReplicatePoseError("REPLICATE_POSE_VERSION is not configured")

    data_uri = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")
    payload: dict[str, Any] = {
        "version": version,
        "input": {
            "image": data_uri,
            "rotate_pitch": pitch_arg,
            "rotate_yaw": yaw_arg,
            "crop_factor": float(crop_factor),
            "output_format": "jpg",
            "output_quality": 95,
        },
    }

    t0 = time.monotonic()
    with httpx.Client(timeout=timeout) as client:
        resp: httpx.Response | None = None
        for attempt in range(3):
            resp = client.post(
                _PREDICTIONS_URL,
                headers=_headers(prefer_wait=min(60, int(timeout))),
                json=payload,
            )
            if resp.status_code == 429 and attempt < 2:
                retry_after = 10.0
                try:
                    body_j = resp.json()
                    if isinstance(body_j, dict) and body_j.get("retry_after"):
                        retry_after = float(body_j["retry_after"])
                except Exception:
                    pass
                wait_s = min(max(retry_after, 1.0), 15.0)
                if time.monotonic() - t0 + wait_s < timeout:
                    log.info("Replicate pose 429; sleeping %.1fs before retry", wait_s)
                    time.sleep(wait_s)
                    continue
            break
        assert resp is not None
        if resp.status_code >= 400:
            raise ReplicatePoseError(
                f"Replicate pose HTTP {resp.status_code}",
                status=resp.status_code,
                body=resp.text[:500],
            )
        data = resp.json()

        poll_url = (data.get("urls") or {}).get("get")
        while data.get("status") in ("starting", "processing"):
            if time.monotonic() - t0 > timeout:
                raise ReplicatePoseError("Replicate pose timed out")
            if not poll_url:
                break
            time.sleep(0.5)
            pr = client.get(poll_url, headers=_headers())
            if pr.status_code >= 400:
                raise ReplicatePoseError(
                    f"Replicate pose poll HTTP {pr.status_code}",
                    status=pr.status_code,
                )
            data = pr.json()

        if data.get("status") != "succeeded":
            raise ReplicatePoseError(
                f"Replicate pose status={data.get('status')} error={data.get('error')}"
            )

        out = data.get("output")
        out_url = out[0] if isinstance(out, list) and out else (out if isinstance(out, str) else None)
        if not out_url:
            raise ReplicatePoseError("Replicate pose returned empty output")

        img_resp = client.get(out_url, headers={"User-Agent": _USER_AGENT})
        if img_resp.status_code >= 400 or not img_resp.content:
            raise ReplicatePoseError(
                f"Replicate pose download HTTP {img_resp.status_code}",
                status=img_resp.status_code,
            )
        out_bytes = img_resp.content

    meta = {
        "ok": True,
        "model": config.REPLICATE_POSE_MODEL,
        "prediction_id": data.get("id"),
        "rotate_pitch": pitch_arg,
        "rotate_yaw": yaw_arg,
        "total_time": round(time.monotonic() - t0, 3),
    }
    return out_bytes, meta
