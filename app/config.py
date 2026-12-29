import math
import os
from pathlib import Path

MODEL_PATH = Path(
    os.getenv(
        "GATE_MODEL_PATH",
        str(Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"),
    )
)

MAX_UPLOAD_BYTES = int(os.getenv("GATE_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))
MAX_IMAGE_SIDE = int(os.getenv("GATE_MAX_IMAGE_SIDE", "1600"))

# Reject if |angle| exceeds these (degrees)
MAX_YAW_DEG = float(os.getenv("GATE_MAX_YAW_DEG", "25"))
MAX_PITCH_DEG = float(os.getenv("GATE_MAX_PITCH_DEG", "25"))
MAX_ROLL_DEG = float(os.getenv("GATE_MAX_ROLL_DEG", "28"))

# Subject Laplacian (non-white pixels) — trash floor only. Soft phone JPEGs
# that look OK far away but mushy up close are gated by FACE_BLUR_* instead.
MIN_BLUR_VARIANCE = float(os.getenv("GATE_MIN_BLUR_VARIANCE", "10"))

# Face-mesh hull Laplacian after resize to 256px height.
# Disabled 2026-12-23 (0 = off): see docs/face-blur-gate-disabled.md —
# Laplacian variance on smooth skin/phone denoise rejects usable selfies
# (e.g. 20261223T004126Z_blur_selfie face_blur=46.5). Metric is still recorded.
GATE_FACE_BLUR_REJECT = float(os.getenv("GATE_FACE_BLUR_REJECT", "0"))
GATE_FACE_BLUR_WARN = float(os.getenv("GATE_FACE_BLUR_WARN", "0"))

# Soft warning (does not fail gate): forehead→chin height as a fraction of
# frame height. Calibrated on prod pairs (2026-11): Roman close selfie
# 20261101T073543Z ≈ 0.381; arms-length / distant uploads often ≤0.34;
# already-tight passport crops sit ≥0.42. Default 0.37 catches close phones
# without nailing every mid-frame selfie.
WARN_FACE_HEIGHT_FRAC = float(os.getenv("GATE_WARN_FACE_HEIGHT_FRAC", "0.37"))

# Hard-reject near-grayscale faces (B&W / desaturated). Face-oval chroma p90
# below this → reason=grayscale. Calibrated on Olga B&W (~10.6) vs muted color
# false-positive (~13.2) / typical color (≥16). 14.0 rejected a flash selfie that
# was clearly color; 12.5 keeps real B&W out with margin.
MIN_FACE_CHROMA_P90 = float(os.getenv("GATE_MIN_FACE_CHROMA_P90", "12.5"))

# OFIQ IlluminationUniformity (ISO/IEC 29794-5, python-ofiq / BSI reference).
# scalar 0–100, higher = more even L/R cheek lighting. Госуслуги reject
# "лицо неравномерно освещено" (Elena 2026-11-29, L/R Δ=27% → scalar 37 in /
# 33 out). Calibrated 2026-11-29 on 60 prod pairs at 1600 px:
# population in p25=71 / p50=83 / p90=91; confirmed-bad anchors score ≤37,
# competitor edit with Δ=34% scores 67. REJECT=45 cuts only confirmed extreme
# (0/33/35/37, zero false positives in sample); WARN=65 advises the 49–63
# band; EDIT_MIN=68 catches every bad edited output incl. the Δ=34% one.
OFIQ_ENABLED = os.getenv("OFIQ_ENABLED", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
GATE_ILLUM_SCALAR_REJECT = float(os.getenv("GATE_ILLUM_SCALAR_REJECT", "40.5"))
GATE_ILLUM_SCALAR_WARN = float(os.getenv("GATE_ILLUM_SCALAR_WARN", "58.5"))

# OFIQ HeadPoseYaw / HeadPosePitch (ISO/IEC 29794-5:2025, 3DDFA-V2 CNN, degrees).
# ICAO Doc 9303 passport tolerance is ±5° for yaw & pitch (2D crop fixes roll only).
# Calibrated 2026-12-19 on 48 prod pairs:
# |yaw| p50=1.68° / p90=3.62° / max=6.40°; |pitch| p50=4.02° / p75=7.64° / p90=11.33° / max=13.56°.
# Gosuslugi-rejected anchor (20261219T030111Z_upload): pitch=+6.6° in / +5.8° out.
# Reject thresholds raised 2026-12-21: borderline pose (yaw/pitch 8–15°) passes the gate
# and is leveled by the post-Gemini LivePortrait pose fix (POSE_FIX_*_MIN_DEG=5°).
# OFIQ HeadPosePitch hard reject. <= 0 disables it (MediaPipe MAX_PITCH_DEG still applies).
GATE_OFIQ_PITCH_REJECT = float(os.getenv("GATE_OFIQ_PITCH_REJECT", "0"))
GATE_OFIQ_PITCH_WARN = float(os.getenv("GATE_OFIQ_PITCH_WARN", "5.5"))
# OFIQ HeadPoseYaw hard reject. <= 0 disables it (MediaPipe MAX_YAW_DEG still applies).
GATE_OFIQ_YAW_REJECT = float(os.getenv("GATE_OFIQ_YAW_REJECT", "0"))
GATE_OFIQ_YAW_WARN = float(os.getenv("GATE_OFIQ_YAW_WARN", "5.0"))

# Conditional 3D head-pose leveling before Gemini edit (fofr/expression-editor).
POSE_FIX_ENABLED = os.getenv("POSE_FIX_ENABLED", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
REPLICATE_POSE_MODEL = os.getenv(
    "REPLICATE_POSE_MODEL", "fofr/expression-editor"
).strip()
REPLICATE_POSE_VERSION = os.getenv(
    "REPLICATE_POSE_VERSION",
    "949a601adf95ade48a3b34379e513a29f84b95c73a13fbb2478627f46f829f2c",
).strip()
POSE_FIX_PITCH_MIN_DEG = float(os.getenv("POSE_FIX_PITCH_MIN_DEG", "5.0"))
POSE_FIX_YAW_MIN_DEG = float(os.getenv("POSE_FIX_YAW_MIN_DEG", "5.0"))
POSE_FIX_MAX_CORRECTION_DEG = float(os.getenv("POSE_FIX_MAX_CORRECTION_DEG", "12.0"))
POSE_FIX_TIMEOUT_SEC = float(os.getenv("POSE_FIX_TIMEOUT_SEC", "45.0"))

# Vertical (upper↔lower face) luminance delta %, higher = more uneven.
# OFIQ IlluminationUniformity is L/R cheeks only; Госуслуги still reject
# top/bottom fill (20261216T162019Z_selfie / result 838152…: OFIQ 90 but
# up_lo≈18.9). Calibrated 2026-12-16 on 50 recent prod in.*: up_lo
# p50≈3 / p90≈8 / p95≈13 / max 26. REJECT=15 cuts the monitor-side
# selfie and leaves p95 through; WARN=10 advises the 10–15 band;
# EDIT_MAX=15 matches reject (edited digital stayed ~21).
GATE_VERT_ILLUM_REJECT = float(os.getenv("GATE_VERT_ILLUM_REJECT", "16.5"))
GATE_VERT_ILLUM_WARN = float(os.getenv("GATE_VERT_ILLUM_WARN", "11.0"))
# When the vertical check would reject, ask SAM 3 for a beard/mustache mask
# and remeasure on the remaining skin. Off, missing token, timeout, or an
# empty mask keeps the original reject.
GATE_BEARD_SAM3 = os.getenv("GATE_BEARD_SAM3", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
REPLICATE_SAM3_VERSION = os.getenv(
    "REPLICATE_SAM3_VERSION",
    "1bf97763d5dfd3a1584adca913a8ef4b43c684fca97e04e39e4c50a3a5e09650",
).strip()
GATE_BEARD_SAM3_TIMEOUT_SEC = float(os.getenv("GATE_BEARD_SAM3_TIMEOUT_SEC", "15"))

# BiSeNet CLASS_SKIN left↔right cheek L* delta % (catches strong side lighting
# that OFIQ IlluminationUniformity scores >= 60 on, e.g. 20261224T002907Z_selfie
# at 32.1% rejected by Госуслуги). Set <= 0 to disable.
GATE_SKIN_LR_ILLUM_REJECT = float(os.getenv("GATE_SKIN_LR_ILLUM_REJECT", "30.0"))

CORS_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "GATE_CORS_ORIGINS",
        "https://gosphoto.ru,https://www.gosphoto.ru,http://localhost:5173",
    ).split(",")
    if o.strip()
]

# EDIT_BACKEND=riverflow|openrouter|local|auto
# EDIT_CUTOUT=silueta|u2netp|u2net|mediapipe|rembg|auto (local fallback)
EDIT_BACKEND = os.getenv("EDIT_BACKEND", "riverflow").strip().lower()
# Always run Gemini/Riverflow edit. Ready studio selfies still go through the model.
SKIP_EDIT_IF_READY = os.getenv("SKIP_EDIT_IF_READY", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
EDIT_CUTOUT = os.getenv("EDIT_CUTOUT", "silueta").strip().lower()
REMBG_MODEL = os.getenv("REMBG_MODEL", "u2netp").strip()
MIN_PROCESS_SIDE = int(os.getenv("MIN_PROCESS_SIDE", "900"))
# Hosted cutout before Gemini/Riverflow edit (Replicate 851-labs/background-remover).
PRE_EDIT_REPLICATE_CUTOUT = os.getenv(
    "PRE_EDIT_REPLICATE_CUTOUT", "1"
).strip().lower() in ("1", "true", "yes", "on")
# After Replicate PNG: decontaminate soft-alpha edge colors before white composite.
PRE_EDIT_DECONTAMINATE = os.getenv(
    "PRE_EDIT_DECONTAMINATE", "1"
).strip().lower() in ("1", "true", "yes", "on")
# Unused: after Gemini we keep the Gemini frame. Pose fallback no longer
# restores the pre-cutout when yaw/pitch look worse.
EDIT_POSE_FALLBACK_DEG = float(os.getenv("EDIT_POSE_FALLBACK_DEG", "0.4"))
REPLICATE_API_TOKEN = os.getenv("REPLICATE_API_TOKEN", "").strip()
REPLICATE_API_BASE = os.getenv(
    "REPLICATE_API_BASE", "https://api.replicate.com/v1"
).rstrip("/")
REPLICATE_BG_MODEL = os.getenv(
    "REPLICATE_BG_MODEL", "851-labs/background-remover"
).strip()
# Optional BiRefNet WxH when REPLICATE_BG_MODEL is birefnet; unused for 851-labs.
REPLICATE_BG_RESOLUTION = os.getenv("REPLICATE_BG_RESOLUTION", "1024x1024").strip()
# Optional pin; empty → resolve latest_version from the model endpoint.
REPLICATE_BG_VERSION = os.getenv("REPLICATE_BG_VERSION", "").strip()
REPLICATE_TIMEOUT_SEC = float(os.getenv("REPLICATE_TIMEOUT_SEC", "60"))
REPLICATE_POLL_INTERVAL_SEC = float(os.getenv("REPLICATE_POLL_INTERVAL_SEC", "0.75"))
# POST create/upload 429: retry with Retry-After / exponential backoff.
REPLICATE_429_MAX_ATTEMPTS = max(1, int(os.getenv("REPLICATE_429_MAX_ATTEMPTS", "5")))
REPLICATE_429_MAX_WAIT_SEC = float(os.getenv("REPLICATE_429_MAX_WAIT_SEC", "60"))
REPLICATE_429_BASE_WAIT_SEC = float(os.getenv("REPLICATE_429_BASE_WAIT_SEC", "2"))
SELFIE_SEGMENTER_PATH = Path(
    os.getenv(
        "SELFIE_SEGMENTER_PATH",
        str(
            Path(__file__).resolve().parent.parent
            / "models"
            / "selfie_segmenter.tflite"
        ),
    )
)
U2NETP_MODEL_PATH = Path(
    os.getenv(
        "U2NETP_MODEL_PATH",
        str(Path(__file__).resolve().parent.parent / "models" / "u2netp.onnx"),
    )
)
SILUETA_MODEL_PATH = Path(
    os.getenv(
        "SILUETA_MODEL_PATH",
        str(Path(__file__).resolve().parent.parent / "models" / "silueta.onnx"),
    )
)
U2NET_MODEL_PATH = Path(
    os.getenv(
        "U2NET_MODEL_PATH",
        str(Path(__file__).resolve().parent.parent / "models" / "u2net.onnx"),
    )
)
# yakhyo BiSeNet resnet18 — face parsing for bangs gate
BISENET_MODEL_PATH = Path(
    os.getenv(
        "BISENET_MODEL_PATH",
        str(
            Path(__file__).resolve().parent.parent
            / "models"
            / "bisenet_resnet18.onnx"
        ),
    )
)
# BiSeNet bangs gate thresholds (light brow tip-touch must pass)
BANGS_MID_MIN = float(os.getenv("BANGS_MID_MIN", "0.30"))
BANGS_FALLBACK_MIN = float(os.getenv("BANGS_FALLBACK_MIN", "0.35"))
BANGS_SKIN_TOUCH_MIN = float(os.getenv("BANGS_SKIN_TOUCH_MIN", "0.28"))
BANGS_BROW_TOUCH_MIN = float(os.getenv("BANGS_BROW_TOUCH_MIN", "0.33"))
BANGS_BROWS_MISSING_MID_MIN = float(os.getenv("BANGS_BROWS_MISSING_MID_MIN", "0.25"))
BANGS_BROW_DILATE_PX = int(os.getenv("BANGS_BROW_DILATE_PX", "10"))
BANGS_SKIN_DILATE_PX = int(os.getenv("BANGS_SKIN_DILATE_PX", "6"))
# Fraction of one MediaPipe region covered by hair. The two partial
# thresholds apply together, only on the same side of the face.
CHEEK_HAIR_MIN = float(os.getenv("CHEEK_HAIR_MIN", "0.18"))
SIDE_STRAND_CHEEK_MIN = float(os.getenv("SIDE_STRAND_CHEEK_MIN", "0.10"))
SIDE_STRAND_BROW_MIN = float(os.getenv("SIDE_STRAND_BROW_MIN", "0.04"))

# OpenRouter edit (optional / fallback)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_BASE_URL = os.getenv(
    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
).rstrip("/")
OPENROUTER_IMAGE_MODEL = os.getenv(
    "OPENROUTER_IMAGE_MODEL", "openai/gpt-image-1"
)
# When true, request transparent PNG then composite locally onto white.
OPENROUTER_TRANSPARENT_BG = os.getenv(
    "OPENROUTER_TRANSPARENT_BG", "1"
).strip().lower() in ("1", "true", "yes", "on")
OPENROUTER_TIMEOUT_SEC = float(os.getenv("OPENROUTER_TIMEOUT_SEC", "300"))

# Live /api/process edit (OpenRouter /images). Nano Banana / Gemini 2.5 Flash Image.
RIVERFLOW_MODEL = os.getenv(
    "RIVERFLOW_MODEL", "google/gemini-2.5-flash-image"
).strip()
# Native white-bg + scoring payload. Used when messy hair sits on a light wall.
RIVERFLOW_PRO_MODEL = os.getenv(
    "RIVERFLOW_PRO_MODEL", "sourceful/riverflow-v2.5-pro"
).strip()
EDIT_ROUTE_PRO_ON_MESSY_HAIR = os.getenv(
    "EDIT_ROUTE_PRO_ON_MESSY_HAIR", "0"
).strip().lower() in ("1", "true", "yes", "on")
RIVERFLOW_BG_MODE = os.getenv("RIVERFLOW_BG_MODE", "solid").strip().lower()
RIVERFLOW_BG_HEX = os.getenv("RIVERFLOW_BG_HEX", "#FFFFFF").strip().strip('"').strip("'")
if RIVERFLOW_BG_HEX and not RIVERFLOW_BG_HEX.startswith("#"):
    RIVERFLOW_BG_HEX = f"#{RIVERFLOW_BG_HEX}"
RIVERFLOW_IMAGE_SIZE = os.getenv("RIVERFLOW_IMAGE_SIZE", "1K").strip()
RIVERFLOW_REASONING = os.getenv("RIVERFLOW_REASONING", "medium").strip().lower()
RIVERFLOW_TIMEOUT_SEC = float(
    os.getenv("RIVERFLOW_TIMEOUT_SEC", str(OPENROUTER_TIMEOUT_SEC))
)
# Second Gemini pass after 35×45 crop. Off: it widens the face oval 3–8%
# even with a “do not change geometry” prompt (see docs/post-crop-cleanup-face-widen.md).
# Keep the code path; re-enable only after the model stops reshaping faces.
POST_CROP_CLEANUP_ENABLED = os.getenv(
    "POST_CROP_CLEANUP_ENABLED", "0"
).strip().lower() in ("1", "true", "yes", "on")
POST_CROP_CLEANUP_MODEL = os.getenv(
    "POST_CROP_CLEANUP_MODEL", "google/gemini-2.5-flash-image"
).strip()

# Passport crop — РФ паспорт, п.34.3 адмрегламента ФМС
# https://rg.ru/documents/2011/08/22/pasport-dok.html
# 35×45 mm @ ≥600 dpi → 827×1063 px; JPEG ≤300 KB
# Загран (Госуслуги): same 35×45 @ ≥300 dpi, larger file budget.
# 300 dpi + round() → 413×531, exactly the Gosuslugi floor — they reject it.
# 360 dpi + ceil() → 497×638, still 35×45 mm, above the pixel/DPI minimum.
PASSPORT_WIDTH_MM = 35.0
PASSPORT_HEIGHT_MM = 45.0
PASSPORT_DPI = int(os.getenv("PASSPORT_DPI", "600"))
PASSPORT_WIDTH = int(
    os.getenv(
        "PASSPORT_WIDTH",
        str(round(PASSPORT_WIDTH_MM / 25.4 * PASSPORT_DPI)),
    )
)
PASSPORT_HEIGHT = int(
    os.getenv(
        "PASSPORT_HEIGHT",
        str(round(PASSPORT_HEIGHT_MM / 25.4 * PASSPORT_DPI)),
    )
)
# Crop base ~75% (~33.8 mm). Gosuslugi 70–80% = FMS head 32–36 mm.
# Do not hard-fail "oval ≥80%" from §34.3 — it contradicts the 32 mm floor.
PASSPORT_FACE_RATIO = float(os.getenv("PASSPORT_FACE_RATIO", "0.75"))
# ---------------------------------------------------------------------------
# Face size knob: PASSPORT_FACE_RATIO × FACE_SIZE_EXPERIMENT.
# 2026-12-19: Matched to Gosuslugi reference (face_ratio=0.715, head=32.2 mm,
# top_margin=0.10) → 0.75 × 0.953 ≈ 0.715.
# One knob — do not scatter multipliers elsewhere. Override via env if needed.
# ---------------------------------------------------------------------------
FACE_SIZE_EXPERIMENT = float(os.getenv("FACE_SIZE_EXPERIMENT", "1.0"))
FACE_RATIO_MIN = float(os.getenv("FACE_RATIO_MIN", "0.63"))
FACE_RATIO_MAX = float(os.getenv("FACE_RATIO_MAX", "0.80"))

# Global output contrast boost applied to all cropped photos (+10% by default).
OUTPUT_CONTRAST_BOOST = float(os.getenv("OUTPUT_CONTRAST_BOOST", "1.10"))


def crop_face_ratio_aim() -> float:
    """Head ratio the crop actually aims at (PASSPORT_FACE_RATIO × experiment)."""
    return float(PASSPORT_FACE_RATIO) * float(FACE_SIZE_EXPERIMENT)
# Верхнее поле ~4.5 мм из 45 мм (эталон Госуслуг ~0.097)
PASSPORT_TOP_MARGIN = float(os.getenv("PASSPORT_TOP_MARGIN", "0.10"))
HEAD_HEIGHT_MM_MIN = float(os.getenv("HEAD_HEIGHT_MM_MIN", "28"))
HEAD_HEIGHT_MM_MAX = float(os.getenv("HEAD_HEIGHT_MM_MAX", "36"))
HEAD_WIDTH_MM_MIN = float(os.getenv("HEAD_WIDTH_MM_MIN", "18"))
HEAD_WIDTH_MM_MAX = float(os.getenv("HEAD_WIDTH_MM_MAX", "25"))
# Crop window width vs 35×45. "auto" squeezes 3:4 Gemini into 35×45 (~1.066) —
# looked too narrow on prod, default off (1.0). Clipped to [1, MAX].
PASSPORT_CROP_WIDTH_CORR = os.getenv("PASSPORT_CROP_WIDTH_CORR", "1").strip()
PASSPORT_CROP_WIDTH_CORR_MAX = float(os.getenv("PASSPORT_CROP_WIDTH_CORR_MAX", "1.12"))
JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", "92"))
JPEG_MAX_BYTES = int(os.getenv("JPEG_MAX_BYTES", str(300 * 1024)))

DOC_TYPE_PASSPORT_RF = "passport_rf"
DOC_TYPE_ZAGRAN = "zagran"
DEFAULT_DOC_TYPE = DOC_TYPE_PASSPORT_RF
ZAGRAN_DPI = int(os.getenv("ZAGRAN_DPI", "360"))
ZAGRAN_JPEG_MAX_BYTES = int(
    os.getenv("ZAGRAN_JPEG_MAX_BYTES", str(2 * 1024 * 1024))
)


def _doc_pixels(dpi: int) -> tuple[int, int]:
    """Pixel size for 35×45 mm at dpi. Ceil so we never undershoot the millimetres."""
    return (
        math.ceil(PASSPORT_WIDTH_MM / 25.4 * dpi),
        math.ceil(PASSPORT_HEIGHT_MM / 25.4 * dpi),
    )


_ZAGRAN_W, _ZAGRAN_H = _doc_pixels(ZAGRAN_DPI)

DOC_PRESETS: dict[str, dict] = {
    DOC_TYPE_PASSPORT_RF: {
        "doc_type": DOC_TYPE_PASSPORT_RF,
        "label": "Паспорт РФ",
        "dpi": PASSPORT_DPI,
        "width": PASSPORT_WIDTH,
        "height": PASSPORT_HEIGHT,
        "jpeg_max_bytes": JPEG_MAX_BYTES,
    },
    DOC_TYPE_ZAGRAN: {
        "doc_type": DOC_TYPE_ZAGRAN,
        "label": "Загранпаспорт",
        "dpi": ZAGRAN_DPI,
        "width": int(os.getenv("ZAGRAN_WIDTH", str(_ZAGRAN_W))),
        "height": int(os.getenv("ZAGRAN_HEIGHT", str(_ZAGRAN_H))),
        "jpeg_max_bytes": ZAGRAN_JPEG_MAX_BYTES,
    },
}


def resolve_doc_preset(doc_type: str | None) -> dict:
    """Return crop/encode preset for passport_rf | zagran (default RF)."""
    key = (doc_type or "").strip().lower() or DEFAULT_DOC_TYPE
    if key not in DOC_PRESETS:
        key = DEFAULT_DOC_TYPE
    return dict(DOC_PRESETS[key])

# Failed gate uploads land here for review (mounted as a volume in compose).
REJECTEDS_DIR = Path(
    os.getenv(
        "REJECTEDS_DIR",
        str(Path(__file__).resolve().parent.parent / "rejecteds"),
    )
)
REJECTEDS_ENABLED = os.getenv("REJECTEDS_ENABLED", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# Successful /api/process pairs: pairs/<ts>_name/{in.*,out.jpg,meta.json}
PAIRS_DIR = Path(
    os.getenv(
        "PAIRS_DIR",
        str(Path(__file__).resolve().parent.parent / "pairs"),
    )
)
PAIRS_ENABLED = os.getenv("PAIRS_ENABLED", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# Shareable result pages: results/<32-hex>/{digital.jpg,print.jpg,meta.json}
RESULTS_DIR = Path(
    os.getenv(
        "RESULTS_DIR",
        str(Path(__file__).resolve().parent.parent / "results"),
    )
)
RESULTS_ENABLED = os.getenv("RESULTS_ENABLED", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# Same-day /api/process dedup: cache/<YYYYMMDD>/<sha256>_<doc>_v<ver>.json
PROCESS_CACHE_DIR = Path(
    os.getenv(
        "PROCESS_CACHE_DIR",
        str(Path(__file__).resolve().parent.parent / "cache"),
    )
)
PROCESS_CACHE_ENABLED = os.getenv("PROCESS_CACHE_ENABLED", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
# Bump to invalidate today's cache after prompt/model changes.
PROCESS_CACHE_VERSION = os.getenv("PROCESS_CACHE_VERSION", "7").strip()

# Feedback form → SMTP (mail.antonbutov.com)
SMTP_HOST = os.getenv("SMTP_HOST", "mail.antonbutov.com").strip()
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "mail@antonbutov.com").strip()
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "").strip()
SMTP_FROM = os.getenv("SMTP_FROM", "mail@antonbutov.com").strip()
FEEDBACK_TO = os.getenv("FEEDBACK_TO", "mail@antonbutov.com").strip()
FEEDBACK_RATE_LIMIT = int(os.getenv("FEEDBACK_RATE_LIMIT", "5"))
FEEDBACK_RATE_WINDOW_SEC = int(os.getenv("FEEDBACK_RATE_WINDOW_SEC", "600"))
FEEDBACK_MAX_PHOTO_BYTES = int(
    os.getenv("FEEDBACK_MAX_PHOTO_BYTES", str(5 * 1024 * 1024))
)
FEEDBACK_MAX_MESSAGE_CHARS = int(os.getenv("FEEDBACK_MAX_MESSAGE_CHARS", "4000"))
FEEDBACK_MIN_MESSAGE_CHARS = int(os.getenv("FEEDBACK_MIN_MESSAGE_CHARS", "10"))
FEEDBACK_MAX_FULL_NAME_CHARS = int(os.getenv("FEEDBACK_MAX_FULL_NAME_CHARS", "200"))
FEEDBACK_MIN_FULL_NAME_CHARS = int(os.getenv("FEEDBACK_MIN_FULL_NAME_CHARS", "5"))
FEEDBACK_MAX_GOSUSLUGI_ERROR_CHARS = int(
    os.getenv("FEEDBACK_MAX_GOSUSLUGI_ERROR_CHARS", "1000")
)
FEEDBACK_MIN_GOSUSLUGI_ERROR_CHARS = int(
    os.getenv("FEEDBACK_MIN_GOSUSLUGI_ERROR_CHARS", "3")
)
# Paid result → customer email (attachments)
RESULT_EMAIL_RATE_LIMIT = int(os.getenv("RESULT_EMAIL_RATE_LIMIT", "5"))
RESULT_EMAIL_RATE_WINDOW_SEC = int(os.getenv("RESULT_EMAIL_RATE_WINDOW_SEC", "600"))

# Tochka acquiring — pay-per-result unlock
TOCHKA_ACCESS_TOKEN = os.getenv("TOCHKA_ACCESS_TOKEN", "").strip()
TOCHKA_MERCHANT_ID = os.getenv("TOCHKA_MERCHANT_ID", "").strip()
TOCHKA_CUSTOMER_CODE = os.getenv("TOCHKA_CUSTOMER_CODE", "").strip()
TOCHKA_API_BASE_URL = os.getenv(
    "TOCHKA_API_BASE_URL", "https://enter.tochka.com"
).rstrip("/")
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "https://gosphoto.ru").rstrip("/")
PRICE_KOPECKS = int(os.getenv("PRICE_KOPECKS", "49900"))
FREE_DOWNLOAD_UNLOCK = os.getenv("FREE_DOWNLOAD_UNLOCK", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
PAYMENT_SYNC_INTERVAL_SECONDS = int(os.getenv("PAYMENT_SYNC_INTERVAL_SECONDS", "30"))
PAYMENTS_DIR = Path(
    os.getenv(
        "PAYMENTS_DIR",
        str(Path(__file__).resolve().parent.parent / "payments"),
    )
)
PAYMENTS_ENABLED = os.getenv("PAYMENTS_ENABLED", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# Resume suit upsell (experimental): Pose torso → parallel suit edit → 300 ₽
RESUME_UPSELL_ENABLED = os.getenv("RESUME_UPSELL_ENABLED", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
RESUME_PRICE_KOPECKS = int(os.getenv("RESUME_PRICE_KOPECKS", "30000"))
POSE_MODEL_PATH = Path(
    os.getenv(
        "POSE_MODEL_PATH",
        str(
            Path(__file__).resolve().parent.parent
            / "models"
            / "pose_landmarker_lite.task"
        ),
    )
)
# MediaPipe Pose: min landmark visibility for shoulders
TORSO_MIN_VISIBILITY = float(os.getenv("TORSO_MIN_VISIBILITY", "0.45"))
# Mid-shoulder must sit this far below the nose (fraction of image height)
TORSO_MIN_SHOULDER_DROP = float(os.getenv("TORSO_MIN_SHOULDER_DROP", "0.06"))
# Shoulder width as fraction of image width (filters extreme face-crops)
TORSO_MIN_SHOULDER_WIDTH = float(os.getenv("TORSO_MIN_SHOULDER_WIDTH", "0.12"))
