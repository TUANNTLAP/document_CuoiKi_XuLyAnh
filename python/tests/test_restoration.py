"""Test bước 2 – phục hồi ảnh (TV2). Phần DRUNet tự bỏ qua nếu chưa có weights."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import restoration  # noqa: E402
from pipeline.errors import PipelineError  # noqa: E402


@pytest.fixture(scope="module")
def clean_and_noisy():
    rng = np.random.default_rng(1)
    x = np.linspace(0, 255, 96, dtype=np.float32)
    base = np.stack([np.tile(x, (96, 1)), np.tile(x[:, None], (1, 96)), np.full((96, 96), 128, np.float32)], -1)
    clean = base.astype(np.uint8)
    noisy = np.clip(base + rng.normal(0, 20, base.shape), 0, 255).astype(np.uint8)
    return clean, noisy


def test_metrics_identical_images(clean_and_noisy):
    clean, _ = clean_and_noisy
    assert restoration.psnr(clean, clean) == 99.0
    assert restoration.ssim(clean, clean) == pytest.approx(1.0, abs=1e-6)


def test_ssim_penalises_noise(clean_and_noisy):
    clean, noisy = clean_and_noisy
    assert restoration.ssim(clean, noisy) < 0.95


def test_noise_sigma_estimate_close(clean_and_noisy):
    _, noisy = clean_and_noisy
    assert 12 < restoration.estimate_noise_sigma(noisy) < 28


def test_baseline_and_nlm_improve_psnr(clean_and_noisy):
    clean, noisy = clean_and_noisy
    base = restoration.psnr(clean, noisy)
    assert restoration.psnr(clean, restoration.baseline_denoise(noisy)) > base
    assert restoration.psnr(clean, restoration.nlm_denoise(noisy)) > base


def test_restore_nlm_backend_keeps_shape(monkeypatch, clean_and_noisy):
    _, noisy = clean_and_noisy
    monkeypatch.setenv("RESTORATION_BACKEND", "nlm")
    out = restoration.restore(noisy)
    assert set(out) == {"baseline", "restored"}
    assert all(v.shape == noisy.shape and v.dtype == np.uint8 for v in out.values())


def test_missing_weights_reports_model_missing(monkeypatch, clean_and_noisy):
    """Không có mạng/weights → PipelineError model_missing, không crash."""
    _, noisy = clean_and_noisy
    monkeypatch.setattr(restoration, "_model", None)

    def boom(*args, **kwargs):
        raise OSError("no network")

    import deepinv

    monkeypatch.setattr(deepinv.models, "DRUNet", boom)
    with pytest.raises(PipelineError) as info:
        restoration.drunet_denoise(noisy)
    assert info.value.code == "model_missing"


@pytest.mark.skipif(not restoration.weights_path().exists(), reason="chưa tải weights DRUNet")
def test_drunet_beats_baseline_on_gaussian_noise(clean_and_noisy):
    clean, noisy = clean_and_noisy
    out = restoration.drunet_denoise(noisy, 20)
    assert out.shape == noisy.shape
    assert restoration.psnr(clean, out) > restoration.psnr(clean, restoration.baseline_denoise(noisy))


# --------------------------------------------------------------------------- so sánh trực quan (mã 16)
def _outputs(noisy):
    return {"baseline": restoration.baseline_denoise(noisy), "restored": restoration.nlm_denoise(noisy)}


def test_detail_crop_box_picks_textured_region():
    image = np.full((200, 300, 3), 100, np.uint8)
    image[20:84, 180:244] = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    y, x, size = restoration.detail_crop_box(image, 64)
    assert size == 64 and abs(y - 20) <= 12 and abs(x - 180) <= 12


def test_comparison_with_clean_gives_diffs(clean_and_noisy):
    clean, noisy = clean_and_noisy
    result = restoration.comparison(noisy, _outputs(noisy), clean, crop=48, tile=64)
    assert result["crop_strip"].shape == (26 + 64, 64 * 4, 3)  # noisy, baseline, enhanced, clean
    assert result["diff_baseline"].shape[:2] == noisy.shape[:2]
    assert result["diff_restored"].shape[:2] == noisy.shape[:2]
    assert "clean_note" not in result


def test_comparison_without_clean_has_no_diffs(clean_and_noisy):
    _, noisy = clean_and_noisy
    result = restoration.comparison(noisy, _outputs(noisy), None, crop=48, tile=64)
    assert result["crop_strip"].shape == (26 + 64, 64 * 3, 3)
    assert "diff_baseline" not in result and "diff_restored" not in result


def test_comparison_skips_clean_with_different_aspect(clean_and_noisy):
    clean, noisy = clean_and_noisy
    wide_noisy = np.hstack([noisy, noisy, noisy])  # ảnh ghép rộng gấp 3
    result = restoration.comparison(wide_noisy, _outputs(wide_noisy), clean, crop=48, tile=64)
    assert "diff_restored" not in result and result["clean_note"]
    assert result["crop_strip"].shape[1] == 64 * 3


def test_diff_map_is_dark_where_images_match(clean_and_noisy):
    clean, _ = clean_and_noisy
    same = restoration.diff_map(clean, clean)
    assert (same == same[0, 0]).all()  # mọi điểm ảnh cùng một màu (sai khác 0)
    assert restoration.diff_map(clean, 255 - clean).mean() > same.mean()
