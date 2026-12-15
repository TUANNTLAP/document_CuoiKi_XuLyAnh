"""Kiểm tra "hợp đồng" API giữa app.py và các module pipeline.

Mỗi thành viên được thay thuật toán bên trong module của mình, nhưng các test này phải luôn qua.
Nếu cần đổi API: thống nhất cả nhóm, sửa test + README + app.py trong cùng một commit.
"""
from __future__ import annotations

import numpy as np
import pytest

from pipeline import depth, restoration, retrieval
from pipeline.errors import PipelineError


@pytest.fixture(scope="module")
def image() -> np.ndarray:
    rng = np.random.default_rng(0)
    img = np.zeros((120, 160, 3), np.uint8)
    img[30:90, 40:120] = (40, 160, 220)
    return np.clip(img + rng.normal(0, 20, img.shape), 0, 255).astype(np.uint8)


def test_restoration_contract(image):
    out = restoration.restore(image)
    assert {"baseline", "restored"} <= set(out)
    for result in out.values():
        assert result.dtype == np.uint8 and result.shape == image.shape
    metrics = restoration.evaluate(image, out)
    assert set(metrics) == set(out)
    assert all({"psnr", "ssim"} <= set(m) for m in metrics.values())
    assert {"baseline", "enhanced"} <= set(restoration.METHOD_INFO)


def test_depth_contract(image, tmp_path):
    result = depth.estimate_depth(image)
    h, w = image.shape[:2]
    assert result.depth.shape == (h, w) and result.depth.dtype == np.float32
    assert 0.0 <= float(result.depth.min()) and float(result.depth.max()) <= 1.0
    assert result.foreground_mask.shape == (h, w) and result.foreground_mask.dtype == np.uint8
    assert result.edges.shape == (h, w) and result.edges.dtype == np.uint8

    for intensity in (0.0, 0.5, 1.0):
        effected, soft_mask = depth.apply_effect(image, result.depth, intensity)
        assert effected.shape == image.shape and effected.dtype == np.uint8
        assert soft_mask.shape == (h, w) and soft_mask.dtype == np.uint8
    assert depth.depth_to_color(result.depth).shape == image.shape

    depth.save_depth(tmp_path / "d.png", result.depth)
    assert np.abs(depth.load_depth(tmp_path / "d.png") - result.depth).max() < 1e-3
    assert "method" in depth.METHOD_INFO


def test_retrieval_contract():
    collection = retrieval.list_collection()
    assert collection and all("file" in item for item in collection)
    results = retrieval.search("a cat", top_k=3)
    assert 0 < len(results) <= 3
    scores = [float(r["score"]) for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all({"file", "score"} <= set(r) for r in results)
    with pytest.raises(PipelineError) as error:
        retrieval.search("   ", top_k=3)
    assert error.value.code == "empty_query"
    assert {"method", "supported_languages"} <= set(retrieval.METHOD_INFO)
