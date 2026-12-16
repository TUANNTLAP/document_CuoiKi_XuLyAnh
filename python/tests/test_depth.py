"""Test bước 3 – chiều sâu (TV2). Phần dùng Depth Anything tự bỏ qua nếu chưa có model."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import depth  # noqa: E402
from pipeline.errors import PipelineError  # noqa: E402

MODEL_PRESENT = (depth.HF_CACHE_DIR / "models--depth-anything--Depth-Anything-V2-Small-hf").exists()


@pytest.fixture(scope="module")
def synthetic():
    """Ảnh có 'chủ thể' tròn có hoa văn ở giữa, nền là gradient; depth giả lập: tròn = gần."""
    h, w = 120, 160
    yy, xx = np.mgrid[0:h, 0:w]
    image = np.zeros((h, w, 3), np.uint8)
    image[..., 0] = (xx * 255 / w).astype(np.uint8)
    image[..., 1] = ((np.sin(xx / 3.0) * np.sin(yy / 3.0) + 1) * 100).astype(np.uint8)
    image[..., 2] = (yy * 255 / h).astype(np.uint8)
    circle = ((xx - 80) ** 2 + (yy - 60) ** 2) < 30 ** 2
    depth_map = np.where(circle, 0.9, 0.2).astype(np.float32)
    return image, depth_map, circle


def test_effect_zero_intensity_is_identity(synthetic):
    image, depth_map, _ = synthetic
    out, mask = depth.apply_effect(image, depth_map, 0.0)
    assert np.array_equal(out, image)
    assert mask.dtype == np.uint8 and mask.shape == image.shape[:2]


def test_effect_blurs_background_and_keeps_subject(synthetic):
    image, depth_map, circle = synthetic
    out, mask = depth.apply_effect(image, depth_map, 1.0)
    core = np.zeros_like(circle)
    core[50:70, 70:90] = True
    far = np.zeros_like(circle)
    far[:20, :40] = True
    diff = np.abs(out.astype(int) - image.astype(int)).mean(axis=2)
    assert diff[core].mean() < 3.0          # chủ thể gần như không đổi
    assert diff[far].mean() > diff[core].mean() + 2.0   # hậu cảnh bị làm mờ
    assert mask[far].mean() > 200 and mask[core].mean() < 50


def test_effect_intensity_monotonic(synthetic):
    image, depth_map, _ = synthetic
    changes = [np.abs(depth.apply_effect(image, depth_map, i)[0].astype(int) - image.astype(int)).mean()
               for i in (0.2, 0.6, 1.0)]
    assert changes[0] < changes[1] < changes[2]


def test_effect_clamps_intensity(synthetic):
    image, depth_map, _ = synthetic
    assert np.array_equal(depth.apply_effect(image, depth_map, 5.0)[0], depth.apply_effect(image, depth_map, 1.0)[0])
    assert np.array_equal(depth.apply_effect(image, depth_map, -1.0)[0], image)


def test_pseudo_backend_contract(monkeypatch, synthetic):
    image, _, _ = synthetic
    monkeypatch.setenv("DEPTH_BACKEND", "pseudo")
    result = depth.estimate_depth(image)
    assert result.depth.dtype == np.float32 and result.depth.shape == image.shape[:2]
    assert 0.0 <= result.depth.min() and result.depth.max() <= 1.0
    assert result.foreground_mask.dtype == np.uint8 and result.edges.dtype == np.uint8


def test_save_load_depth_roundtrip(tmp_path, synthetic):
    _, depth_map, _ = synthetic
    depth.save_depth(tmp_path / "d.png", depth_map)
    assert np.abs(depth.load_depth(tmp_path / "d.png") - depth_map).max() < 1e-3


def test_missing_model_reports_model_missing(monkeypatch, synthetic):
    image, _, _ = synthetic
    monkeypatch.setattr(depth, "_model", None)
    monkeypatch.setattr(depth, "_processor", None)
    monkeypatch.delenv("DEPTH_BACKEND", raising=False)
    import transformers

    def boom(*args, **kwargs):
        raise OSError("no network")

    monkeypatch.setattr(transformers.AutoImageProcessor, "from_pretrained", boom)
    with pytest.raises(PipelineError) as info:
        depth.estimate_depth(image)
    assert info.value.code == "model_missing"


@pytest.mark.skipif(not MODEL_PRESENT, reason="chưa tải model Depth Anything")
def test_depth_anything_on_real_image():
    path = Path(__file__).resolve().parents[2] / "pictures" / "input" / "single" / "clean" / "coffee.jpg"
    image = cv2.imread(str(path))
    result = depth.estimate_depth(image)
    assert result.depth.shape == image.shape[:2]
    assert result.depth.std() > 0.1                    # không phẳng
    fraction = (result.foreground_mask > 127).mean()
    assert 0.05 < fraction < 0.95                      # có tách được vùng gần/xa
