"""Bước 2 – Phục hồi ảnh (TV2).

API công khai (app.py chỉ gọi các tên dưới đây; giữ nguyên chữ ký khi thay thuật toán):
    METHOD_INFO: dict[str, str]                         mô tả phương pháp (hiển thị + báo cáo)
    restore(image) -> dict[str, np.ndarray]             {"baseline": ..., "restored": ...}
    evaluate(clean, outputs) -> dict[str, dict]          PSNR/SSIM của từng ảnh trong outputs
    psnr(reference, result) -> float
    ssim(reference, result) -> float

Quy ước ảnh: numpy uint8, BGR, 3 kênh, cùng kích thước với ảnh vào.
Hiện tại: bản tạm do TV1 viết – Gaussian + median (baseline) và Fast NLM (phương pháp nhóm).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

METHOD_INFO = {
    "degradation": "noise",
    "baseline": "Gaussian blur + median filter",
    "enhanced": "Fast Non-local Means denoising",
}


def baseline_denoise(image: np.ndarray) -> np.ndarray:
    """Baseline cổ điển: Gaussian blur rồi lọc trung vị."""
    gaussian = cv2.GaussianBlur(image, (5, 5), 1.2)
    return cv2.medianBlur(gaussian, 3)


def enhanced_denoise(image: np.ndarray) -> np.ndarray:
    """Phương pháp nhóm chọn: Non-local Means giữ màu."""
    return cv2.fastNlMeansDenoisingColored(image, None, 7, 7, 7, 21)


def restore(image: np.ndarray) -> dict[str, np.ndarray]:
    """Phục hồi ảnh ghép/ảnh đơn. Khoá "restored" là đầu vào của bước 3 và bước 4."""
    return {"baseline": baseline_denoise(image), "restored": enhanced_denoise(image)}


def psnr(reference: np.ndarray, result: np.ndarray) -> float:
    mse = float(np.mean((reference.astype(np.float32) - result.astype(np.float32)) ** 2))
    if mse <= 1e-10:
        return 99.0
    return float(20 * math.log10(255.0 / math.sqrt(mse)))


def ssim(reference: np.ndarray, result: np.ndarray) -> float:
    ref = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY).astype(np.float64)
    res = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY).astype(np.float64)
    mu_x, mu_y = ref.mean(), res.mean()
    sigma_x = ((ref - mu_x) ** 2).mean()
    sigma_y = ((res - mu_y) ** 2).mean()
    sigma_xy = ((ref - mu_x) * (res - mu_y)).mean()
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2) /
                 ((mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)))


def evaluate(clean: np.ndarray, outputs: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """So từng ảnh trong outputs với ảnh sạch (ảnh sạch được resize về cùng kích thước)."""
    metrics: dict[str, dict[str, float]] = {}
    for name, image in outputs.items():
        ref = cv2.resize(clean, (image.shape[1], image.shape[0]))
        metrics[name] = {"psnr": psnr(ref, image), "ssim": ssim(ref, image)}
    return metrics
