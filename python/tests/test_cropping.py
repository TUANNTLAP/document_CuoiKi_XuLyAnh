"""Test cắt viền đen ảnh ghép."""
import numpy as np

from pipeline.cropping import crop_to_valid, valid_rectangle


def _trapezoid_mask(h=300, w=900):
    mask = np.full((h, w), 255, np.uint8)
    for x in range(w):
        gap = int(40 * abs(x - w / 2) / (w / 2))
        mask[: 40 - gap, x] = 0
        mask[h - (40 - gap):, x] = 0
    mask[:, :15] = 0
    return mask


def test_rectangle_contains_only_valid_pixels_and_stays_large():
    mask = _trapezoid_mask()
    x, y, w, h = valid_rectangle(mask)
    assert (mask[y:y + h, x:x + w] > 0).all()
    assert w * h > 0.6 * mask.size


def test_full_mask_is_unchanged_and_tiny_region_is_not_cropped():
    image = np.full((100, 120, 3), 7, np.uint8)
    assert crop_to_valid(image, np.full((100, 120), 255, np.uint8)).shape == image.shape
    almost_empty = np.zeros((100, 120), np.uint8)
    almost_empty[:5, :5] = 255
    assert crop_to_valid(image, almost_empty).shape == image.shape
