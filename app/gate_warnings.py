"""Soft (non-blocking) gate advisories — no MediaPipe/OpenCV imports."""

from __future__ import annotations

from . import config

WARNING_MESSAGES = {
    "camera_too_close": (
        "Так Госуслуги реже отклоняют фото, и меньше искажений от близкого "
        "фокуса. Держите камеру на расстоянии вытянутой руки, используйте "
        "селфи-палку или попросите другого человека сделать снимок. "
        "Лишнее по краям обрежется автоматически."
    ),
    "uneven_lighting": (
        "Свет падает на лицо немного сбоку, сверху или снизу. Такое фото "
        "может не пройти проверку на Госуслугах — лучше встать лицом к "
        "окну или источнику света и переснять."
    ),
    "blur_soft": (
        "Фото мягкое — вблизи не хватает резкости, Госуслуги такое могут "
        "не принять. Переснимите при хорошем свете, держите камеру устойчиво "
        "и дождитесь автофокуса."
    ),
    "pose_borderline": (
        "Голова слегка наклонена или повёрнута — Госуслуги могут отклонить "
        "такое фото. Держите камеру строго на уровне глаз, смотрите прямо "
        "в объектив, не опускайте и не задирайте подбородок."
    ),
}


def soft_warnings_for_face_height(
    face_height_frac: float,
    *,
    threshold: float | None = None,
) -> tuple[list[str], str | None]:
    """Soft advisory only — never fails the gate."""
    limit = (
        config.WARN_FACE_HEIGHT_FRAC if threshold is None else float(threshold)
    )
    if face_height_frac > limit:
        return (
            ["camera_too_close"],
            WARNING_MESSAGES["camera_too_close"],
        )
    return [], None


def soft_warning_for_illumination(
    scalar: float | None,
    *,
    threshold: float | None = None,
) -> tuple[list[str], str | None]:
    """Soft advisory for borderline L/R lighting — never fails the gate."""
    if scalar is None:
        return [], None
    limit = (
        config.GATE_ILLUM_SCALAR_WARN if threshold is None else float(threshold)
    )
    if float(scalar) < limit:
        return (
            ["uneven_lighting"],
            WARNING_MESSAGES["uneven_lighting"],
        )
    return [], None


def soft_warning_for_vertical_illumination(
    delta_pct: float | None,
    *,
    threshold: float | None = None,
) -> tuple[list[str], str | None]:
    """Soft advisory for borderline upper↔lower lighting — never fails gate."""
    if delta_pct is None:
        return [], None
    limit = (
        config.GATE_VERT_ILLUM_WARN if threshold is None else float(threshold)
    )
    if float(delta_pct) >= limit:
        return (
            ["uneven_lighting"],
            WARNING_MESSAGES["uneven_lighting"],
        )
    return [], None


def soft_warning_for_face_blur(
    face_blur: float | None,
    *,
    threshold: float | None = None,
) -> tuple[list[str], str | None]:
    """Soft advisory for soft-but-not-trash faces — never fails the gate."""
    if face_blur is None:
        return [], None
    limit = (
        config.GATE_FACE_BLUR_WARN if threshold is None else float(threshold)
    )
    if limit <= 0:
        return [], None
    if float(face_blur) < limit:
        return (
            ["blur_soft"],
            WARNING_MESSAGES["blur_soft"],
        )
    return [], None


def soft_warning_for_head_pose(
    pitch_deg: float | None,
    yaw_deg: float | None,
    *,
    pitch_threshold: float | None = None,
    yaw_threshold: float | None = None,
) -> tuple[list[str], str | None]:
    """Soft advisory for borderline OFIQ head pitch/yaw — never fails gate."""
    p_limit = (
        config.GATE_OFIQ_PITCH_WARN
        if pitch_threshold is None
        else float(pitch_threshold)
    )
    y_limit = (
        config.GATE_OFIQ_YAW_WARN
        if yaw_threshold is None
        else float(yaw_threshold)
    )
    if (pitch_deg is not None and abs(float(pitch_deg)) >= p_limit) or (
        yaw_deg is not None and abs(float(yaw_deg)) >= y_limit
    ):
        return (
            ["pose_borderline"],
            WARNING_MESSAGES["pose_borderline"],
        )
    return [], None
