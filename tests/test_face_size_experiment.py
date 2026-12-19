"""Default face-size knob: 0.953 × 0.75 ≈ 0.715 (Gosuslugi reference match)."""

from app import config


def test_face_size_experiment_default():
    assert abs(float(config.FACE_SIZE_EXPERIMENT) - 0.953) < 1e-9
    assert abs(config.crop_face_ratio_aim() - 0.75 * 0.953) < 1e-9
    assert config.PASSPORT_FACE_RATIO == 0.75
