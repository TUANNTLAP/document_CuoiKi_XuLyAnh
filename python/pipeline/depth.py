"""Bước 3 – Xử lý theo chiều sâu (TV2).

API công khai (giữ nguyên chữ ký; app.py chỉ gọi các tên dưới đây):
    METHOD_INFO: dict[str, str]
    estimate_depth(image) -> DepthResult
        .depth            float32 [0, 1], cùng HxW với ảnh, 1 = gần
        .foreground_mask  uint8 0–255 (vùng gần, mép mờ dần, bám theo biên ảnh)
        .edges            uint8 0/255 (biên đối tượng)
    apply_effect(image, depth, intensity) -> (effect_bgr, soft_mask_uint8)
        intensity trong [0, 1]; 0 = không hiệu ứng. soft_mask 0–255: 255 = vùng hậu cảnh bị làm mờ.
    depth_to_color(depth) -> ảnh BGR để hiển thị
    save_depth(path, depth) / load_depth(path)   lưu/đọc depth thô (PNG 16 bit) cho route /api/effect

Cách làm:
  1. Relative depth: Depth Anything V2 Small (Yang et al., NeurIPS 2024; ~25 M tham số, ~100 MB,
     HuggingFace `depth-anything/Depth-Anything-V2-Small-hf`). Đầu ra là độ chênh lệch tương đối
     (lớn = gần) → chuẩn hoá percentile 1–99 về [0, 1].
  2. Vùng chọn mềm: ngưỡng Otsu trên depth → hàm smoothstep có mép mờ dần → guided filter
     (He et al. 2010, dùng ảnh màu làm hướng dẫn) để mép bám theo biên thật của đối tượng.
  3. Hiệu ứng "chân dung": làm mờ hậu cảnh theo nhiều mức, mức mờ tăng dần theo khoảng cách depth
     so với vùng lấy nét; cường độ 0–1 điều khiển độ mờ tối đa.

Weights tự tải lần đầu vào `python/models/hf/`. Thiếu weights và không tải được →
PipelineError("model_missing", ...).

Biến môi trường: DEPTH_BACKEND=depth-anything (mặc định) | pseudo   (`pseudo` = heuristic chạy offline,
chỉ để thử/so sánh, chất lượng thấp).
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .errors import PipelineError
from .paths import MODELS_DIR

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
HF_CACHE_DIR = MODELS_DIR / "hf"
DEFAULT_BACKEND = "depth-anything"

METHOD_INFO = {
    "method": "Depth Anything V2 Small (relative depth) + guided-filter soft mask",
    "model_status": f"{MODEL_ID}, tự tải vào python/models/hf/ lần chạy đầu (~100 MB)",
}


@dataclass
class DepthResult:
    depth: np.ndarray
    foreground_mask: np.ndarray
    edges: np.ndarray


# --------------------------------------------------------------------------- ước lượng depth
_model = None
_processor = None
_model_lock = threading.Lock()


def _load_model():
    global _model, _processor
    with _model_lock:
        if _model is not None:
            return _processor, _model
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        except ImportError as error:
            raise PipelineError(
                "model_missing",
                "Thiếu thư viện transformers/torch cho bước chiều sâu. "
                "Chạy: python -m pip install -r python\\requirements.txt",
            ) from error
        try:
            cache = str(HF_CACHE_DIR)
            processor = AutoImageProcessor.from_pretrained(MODEL_ID, cache_dir=cache)
            model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID, cache_dir=cache).eval()
        except Exception as error:  # không có mạng, file hỏng...
            raise PipelineError(
                "model_missing",
                f"Chưa có model độ sâu {MODEL_ID} (~100 MB) và không tải được. "
                f"Cần mạng ở lần chạy đầu, hoặc chép thư mục model vào {HF_CACHE_DIR}. "
                f"Có thể đặt DEPTH_BACKEND=pseudo để chạy offline (chất lượng thấp). Chi tiết: {error}",
            ) from error
        _processor, _model = processor, model
        return _processor, _model


def _normalize(depth: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(depth, [1, 99])
    if hi - lo < 1e-6:
        return np.full(depth.shape, 0.5, np.float32)
    return np.clip((depth - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _model_depth(image: np.ndarray) -> np.ndarray:
    import torch

    processor, model = _load_model()
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    inputs = processor(images=rgb, return_tensors="pt")
    with torch.no_grad():
        predicted = model(**inputs).predicted_depth          # (1, h', w'), lớn = gần
    h, w = image.shape[:2]
    resized = torch.nn.functional.interpolate(
        predicted.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False)
    return _normalize(resized.squeeze().numpy())


def _pseudo_depth(image: np.ndarray) -> np.ndarray:
    """Heuristic offline: vùng rõ nét, bão hoà màu cao được coi là gần hơn (chất lượng thấp)."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    contrast = cv2.GaussianBlur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (21, 21), 8)
    contrast = cv2.normalize(contrast, None, 0, 1, cv2.NORM_MINMAX)
    l_channel = lab[:, :, 0].astype(np.float32) / 255.0
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32) / 255.0
    depth = cv2.addWeighted(contrast, 0.55, saturation, 0.25, 0)
    depth = cv2.addWeighted(depth, 1.0, l_channel, 0.20, 0)
    depth = cv2.GaussianBlur(depth, (31, 31), 7)
    return _normalize(depth)


def _backend() -> str:
    return os.environ.get("DEPTH_BACKEND", DEFAULT_BACKEND).strip().lower()


# --------------------------------------------------------------------------- vùng chọn mềm
def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Guided filter (He et al.) cho guide 1 kênh float32 [0,1] và src float32 [0,1]."""
    ksize = (2 * radius + 1, 2 * radius + 1)

    def mean(a: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(a, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)

    mean_g, mean_s = mean(guide), mean(src)
    cov = mean(guide * src) - mean_g * mean_s
    var = mean(guide * guide) - mean_g * mean_g
    a = cov / (var + eps)
    b = mean_s - a * mean_g
    return mean(a) * guide + mean(b)


def _otsu_threshold(depth: np.ndarray) -> float:
    """Otsu trên depth, trả về trung điểm giữa trung bình lớp xa và lớp gần (ổn định hơn ngưỡng thô)."""
    value, _ = cv2.threshold((depth * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = float(value) / 255.0
    far, near = depth[depth <= threshold], depth[depth > threshold]
    if far.size == 0 or near.size == 0:
        return threshold
    return float((far.mean() + near.mean()) / 2.0)


def soft_foreground(image: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, float]:
    """Vùng gần (float32 [0,1], 1 = nét/chủ thể) với mép mờ dần bám biên ảnh, và ngưỡng đã dùng."""
    threshold = _otsu_threshold(depth)
    width = 0.08
    t = np.clip((depth - (threshold - width)) / (2 * width), 0.0, 1.0)
    soft = t * t * (3 - 2 * t)                                    # smoothstep
    guide = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    radius = max(4, int(round(max(image.shape[:2]) / 150)))
    refined = guided_filter(guide, soft.astype(np.float32), radius, 1e-3)
    return np.clip(refined, 0.0, 1.0).astype(np.float32), threshold


def _object_edges(foreground: np.ndarray) -> np.ndarray:
    binary = (foreground >= 0.5).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    outline = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel)
    return cv2.dilate(outline, kernel, iterations=1)


def estimate_depth(image: np.ndarray) -> DepthResult:
    """Ước lượng depth tương đối trên ảnh đã phục hồi, kèm vùng chọn mềm và biên đối tượng."""
    depth = _pseudo_depth(image) if _backend() == "pseudo" else _model_depth(image)
    foreground, _ = soft_foreground(image, depth)
    return DepthResult(
        depth=depth,
        foreground_mask=(foreground * 255).astype(np.uint8),
        edges=_object_edges(foreground),
    )


# --------------------------------------------------------------------------- hiệu ứng
def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Làm mờ Gauss; sigma lớn thì thu nhỏ ảnh trước (nhanh hơn nhiều lần, kết quả gần như nhau)."""
    factor = sigma / 4.0
    if factor < 2.0:
        return cv2.GaussianBlur(image, (0, 0), sigma)
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(1, int(w / factor)), max(1, int(h / factor))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / factor)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def apply_effect(image: np.ndarray, depth: np.ndarray, intensity: float) -> tuple[np.ndarray, np.ndarray]:
    """Làm mờ hậu cảnh kiểu chân dung. Trả về (ảnh hiệu ứng, soft mask 0–255; 255 = hậu cảnh mờ).

    Mức mờ tăng dần theo khoảng cách depth tới vùng lấy nét; chủ thể giữ nguyên.
    """
    intensity = float(np.clip(intensity, 0.0, 1.0))
    foreground, threshold = soft_foreground(image, depth)
    background = 1.0 - foreground
    if intensity <= 0.0:
        return image.copy(), (background * 255).astype(np.uint8)

    # Mờ nhiều tầng: sigma tối đa tỉ lệ với kích thước ảnh và cường độ
    sigma_max = intensity * 0.03 * max(image.shape[:2])
    levels = [_blur(image, max(0.5, sigma_max * k)).astype(np.float32) for k in (1 / 3, 2 / 3, 1.0)]
    # Hậu cảnh càng xa (depth càng thấp so với ngưỡng) càng mờ nhiều
    distance = np.clip((threshold - depth) / max(threshold, 1e-3), 0.0, 1.0)
    distance = cv2.GaussianBlur(distance.astype(np.float32), (0, 0), 3)
    # Nội suy tuyến tính giữa [ảnh gốc, mờ 1/3, mờ 2/3, mờ tối đa] theo distance*3
    layers = [image.astype(np.float32)] + levels
    position = distance * 3.0
    blurred = layers[0]
    for i in range(3):
        weight = np.clip(position - i, 0.0, 1.0)[..., None]
        blurred = blurred * (1 - weight) + layers[i + 1] * weight
    alpha = background[..., None]
    effected = image.astype(np.float32) * (1 - alpha) + blurred * alpha
    return np.clip(effected, 0, 255).astype(np.uint8), (background * 255).astype(np.uint8)


# --------------------------------------------------------------------------- hiển thị / lưu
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
