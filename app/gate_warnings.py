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
    if float(face_blur) < limit:
        return (
            ["blur_soft"],
            WARNING_MESSAGES["blur_soft"],
        )
    return [], None
