"""Bước 3 – Xử lý theo chiều sâu (TV2).

API công khai (giữ nguyên chữ ký khi thay bằng MiDaS / Depth Anything):
    METHOD_INFO: dict[str, str]
    estimate_depth(image) -> DepthResult
        .depth            float32 [0, 1], cùng HxW với ảnh, 1 = gần
        .foreground_mask  uint8 0–255 (vùng gần, mép mờ dần)
        .edges            uint8 0/255 (biên đối tượng)
    apply_effect(image, depth, intensity) -> (effect_bgr, soft_mask_uint8)
        intensity trong [0, 1]; 0 = không hiệu ứng
    depth_to_color(depth) -> ảnh BGR để hiển thị
    save_depth(path, depth) / load_depth(path)   lưu/đọc depth thô (PNG 16 bit) cho route /api/effect

Hiện tại: pseudo-depth chạy offline do TV1 viết làm bản tạm.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

METHOD_INFO = {
    "method": "Offline pseudo-depth fallback",
    "model_status": "MiDaS/Depth Anything weights are optional and not bundled",
}


@dataclass
class DepthResult:
    depth: np.ndarray
    foreground_mask: np.ndarray
    edges: np.ndarray


def estimate_depth(image: np.ndarray) -> DepthResult:
    """Pseudo-depth: vùng rõ nét, bão hoà màu cao được coi là gần hơn."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    contrast = cv2.Laplacian(gray, cv2.CV_32F)
    contrast = cv2.GaussianBlur(np.abs(contrast), (21, 21), 8)
    contrast = cv2.normalize(contrast, None, 0, 1, cv2.NORM_MINMAX)

    l_channel = lab[:, :, 0].astype(np.float32) / 255.0
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32) / 255.0
    depth = cv2.addWeighted(contrast, 0.55, saturation, 0.25, 0)
    depth = cv2.addWeighted(depth, 1.0, l_channel, 0.20, 0)
    depth = cv2.GaussianBlur(depth, (31, 31), 7)
    depth = np.clip(cv2.normalize(depth, None, 0, 1, cv2.NORM_MINMAX), 0.0, 1.0).astype(np.float32)

    threshold = float(np.quantile(depth, 0.58))
    foreground = (depth >= threshold).astype(np.uint8) * 255
    foreground = cv2.GaussianBlur(foreground, (0, 0), 7)
    foreground = cv2.normalize(foreground, None, 0, 255, cv2.NORM_MINMAX)
    edges = cv2.Canny((depth * 255).astype(np.uint8), 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    return DepthResult(depth=depth, foreground_mask=foreground, edges=edges)


def apply_effect(image: np.ndarray, depth: np.ndarray, intensity: float) -> tuple[np.ndarray, np.ndarray]:
    """Làm mờ hậu cảnh theo vùng chọn mềm. Trả về (ảnh hiệu ứng, soft mask 0–255)."""
    intensity = float(np.clip(intensity, 0.0, 1.0))
    blur_amount = max(3, int(round(3 + intensity * 19)))
    if blur_amount % 2 == 0:
        blur_amount += 1
    blurred = cv2.GaussianBlur(image, (blur_amount, blur_amount), 0)
    focus = np.clip(depth, 0.0, 1.0)
    focus = cv2.GaussianBlur(focus, (21, 21), 6)
    threshold = float(np.quantile(focus, 0.58))
    soft_mask = np.clip((threshold + 0.30 - focus) / 0.30, 0.0, 1.0)
    soft_mask = cv2.GaussianBlur(soft_mask, (0, 0), 5)
    alpha = soft_mask[:, :, None] * intensity
    effected = image.astype(np.float32) * (1 - alpha) + blurred.astype(np.float32) * alpha
    return np.clip(effected, 0, 255).astype(np.uint8), (soft_mask * 255).astype(np.uint8)


def depth_to_color(depth: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap((np.clip(depth, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)


def save_depth(path: Path, depth: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), (np.clip(depth, 0, 1) * 65535).astype(np.uint16)):
        raise OSError(f"Không thể ghi depth: {path}")


def load_depth(path: Path) -> np.ndarray:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise OSError(f"Không đọc được depth: {path}")
    return raw.astype(np.float32) / 65535.0
