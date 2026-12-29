import numpy as np

from app.readiness import assess_readiness


def _portrait(*, bg, person=(40, 55, 80), size=(400, 300)) -> np.ndarray:
    h, w = size
    bgr = np.full((h, w, 3), bg, dtype=np.uint8)
    # torso + head blob (not landmark-perfect; readiness uses mask/frame)
    bgr[120:380, 90:210] = person
    bgr[60:160, 105:195] = person
    return bgr


def test_studio_white_ready():
    bgr = _portrait(bg=255)
    r = assess_readiness(bgr)
    assert r.ready is True
    assert r.reason == "studio_ready"
    assert r.scores["frame_ok"] is True
    assert r.scores["frame_white_frac"] >= 0.97


def test_gray_wall_not_ready():
    bgr = _portrait(bg=(180, 180, 180))
    r = assess_readiness(bgr)
    assert r.ready is False


def test_colored_wall_not_ready():
    bgr = _portrait(bg=(210, 190, 140))
    r = assess_readiness(bgr)
    assert r.ready is False


def test_white_with_shadow_band_not_ready():
    bgr = _portrait(bg=255)
    bgr[:200, :40] = (210, 210, 210)
    r = assess_readiness(bgr)
    assert r.ready is False


def test_near_white_studio_border_not_ready():
    """Off-white plates and 228 spots must take the full edit path."""
    bgr = _portrait(bg=250)
    bgr[:12, 40:80] = (228, 228, 228)
    bgr[100:140, 200:240] = (230, 230, 230)
    r = assess_readiness(bgr)
    assert r.ready is False, r.as_dict()


def test_cream_wall_not_ready():
    bgr = _portrait(bg=(248, 244, 236))
    r = assess_readiness(bgr)
    assert r.ready is False


def test_bottom_shadow_does_not_veto_pure_white_frame():
    """Lower clothing/shadow band is ignored; top and sides decide."""
    bgr = _portrait(bg=255)
    bgr[-40:, :] = (180, 180, 180)
    r = assess_readiness(bgr)
    assert r.ready is True, r.as_dict()


def test_as_dict_shape():
    bgr = _portrait(bg=255)
    d = assess_readiness(bgr).as_dict()
    assert set(d) >= {"ready", "reason", "reasons", "scores", "source"}
