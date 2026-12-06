import numpy as np

from app.compose_bg import composite_on_white, densify_light_hair_alpha


def test_opaque_bgr_unchanged_shape():
    img = np.full((10, 10, 3), (40, 80, 120), np.uint8)
    out = composite_on_white(img)
    assert out.shape == (10, 10, 3)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, img)


def test_fully_transparent_becomes_white():
    bgra = np.zeros((8, 8, 4), np.uint8)
    bgra[:, :, 0] = 0
    bgra[:, :, 1] = 0
    bgra[:, :, 2] = 255
    bgra[:, :, 3] = 0
    out = composite_on_white(bgra)
    assert np.all(out == 255)


def test_half_alpha_blends_toward_white():
    bgra = np.zeros((4, 4, 4), np.uint8)
    bgra[:, :, 0] = 0
    bgra[:, :, 1] = 0
    bgra[:, :, 2] = 0
    bgra[:, :, 3] = 128
    out = composite_on_white(bgra)
    assert 120 <= int(out[0, 0, 0]) <= 140


def test_densify_closes_crown_holes_keeps_wall():
    """Synthetic gray crown with alpha holes; flat wall stays transparent."""
    h, w = 80, 60
    orig = np.full((h, w, 3), 240, np.uint8)  # flat wall
    # Textured gray hair mass in crown center
    rng = np.random.default_rng(0)
    hair = rng.integers(160, 200, size=(28, 30, 3), dtype=np.uint8)
    orig[2:30, 15:45] = hair

    cut = np.zeros((h, w, 4), np.uint8)
    cut[2:30, 15:45, :3] = hair
    cut[2:30, 15:45, 3] = 255
    # Punch swiss-cheese holes inside hair
    cut[8:14, 22:28, 3] = 0
    cut[16:20, 30:36, 3] = 20
    # Far wall stays alpha 0
    assert cut[60, 10, 3] == 0

    out = densify_light_hair_alpha(cut, orig)
    assert out.shape == cut.shape
    # Holes inside hair raised
    assert int(out[10, 25, 3]) >= 200
    assert int(out[18, 33, 3]) >= 200
    # RGB restored toward original hair (not pure white)
    assert int(out[10, 25].min()) < 230
    # Flat wall still transparent
    assert int(out[60, 10, 3]) == 0
    on_white = composite_on_white(out)
    assert int(on_white[60, 10].min()) >= 250
