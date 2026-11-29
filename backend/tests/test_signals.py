import cv2
import numpy as np
from app.core.passive import analyze_passive, moire_score, glare_score
from app.core.quality import assess_quality
from app.core.detector import expanded_face_crop


def test_moire_detects_periodic_grid_more_than_noise():
    rng = np.random.default_rng(0)
    noise = rng.normal(128, 30, (128, 128)).clip(0, 255).astype(np.uint8)
    xx = np.arange(128)
    grid = (128 + 80 * np.sign(np.sin(xx * 2.1))[None, :] * np.ones((128, 1))).clip(0, 255).astype(np.uint8)
    assert moire_score(grid) > moire_score(noise)


def test_glare():
    img = np.full((100, 100, 3), 120, np.uint8)
    img[:20, :20] = 255
    assert glare_score(img) > 0.5 and glare_score(np.full((100, 100, 3), 120, np.uint8)) == 0.0


def test_quality_flags_blur_and_dark():
    sharp = np.random.default_rng(2).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    blurry = cv2.GaussianBlur(sharp, (51, 51), 0)
    dark = (sharp * 0.1).astype(np.uint8)
    box = (60, 60, 160, 160)
    assert not [i for i in assess_quality(sharp, box).issues if "blur" in i]
    assert any("blur" in i for i in assess_quality(blurry, box).issues)
    assert any("dark" in i for i in assess_quality(dark, box).issues)


def test_crop_shifts_into_frame_and_keeps_size():
    img = np.zeros((200, 300, 3), np.uint8)
    for box in [(0, 0, 60, 60), (240, 140, 60, 60), (100, 50, 80, 80)]:
        c = expanded_face_crop(img, box, 2.7, 80)
        assert c is not None and c.shape == (80, 80, 3)
