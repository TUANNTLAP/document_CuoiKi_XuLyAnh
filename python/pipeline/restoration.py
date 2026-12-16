"""Bước 2 – Phục hồi ảnh (TV2).

Kiểu hỏng chính của nhóm: **nhiễu Gauss cộng** (bộ ảnh `pictures/input/*/noise/`, sigma = 25).

API công khai (app.py chỉ gọi các tên dưới đây; giữ nguyên chữ ký khi thay thuật toán):
    METHOD_INFO: dict[str, str]                         mô tả phương pháp (hiển thị + báo cáo)
    restore(image) -> dict[str, np.ndarray]             {"baseline": ..., "restored": ...}
    evaluate(clean, outputs) -> dict[str, dict]          PSNR/SSIM của từng ảnh trong outputs
    psnr(reference, result) -> float
    ssim(reference, result) -> float

Quy ước ảnh: numpy uint8, BGR, 3 kênh, cùng kích thước với ảnh vào.

Hai phương pháp:
  * baseline  – cổ điển: Gaussian blur + lọc trung vị (không cần model, rất nhanh).
  * restored  – DRUNet (Zhang et al., TPAMI 2021) lấy từ thư viện `deepinv`, bản màu tinh chỉnh
                "drunet_deepinv_color_finetune_22k" (~125 MB). Mạng nhận ảnh nhiễu kèm bản đồ sigma.
                Weights tự tải lần đầu vào `python/models/torch_hub/checkpoints/`; thiếu weights và
                không tải được → PipelineError("model_missing", ...).

Biến môi trường:
    RESTORATION_BACKEND=drunet (mặc định) | nlm   `nlm` = Non-local Means, chạy offline, dùng để
                                                   so sánh hoặc khi không tải được model.
    RESTORATION_SIGMA=<0..255>                    ép sigma nhiễu (mặc định: tự ước lượng).
"""
from __future__ import annotations

import math
import os
import threading

import cv2
import numpy as np

from .errors import PipelineError
from .paths import MODELS_DIR

DEFAULT_BACKEND = "drunet"
WEIGHTS_NAME = "drunet_deepinv_color_finetune_22k.pth"
TORCH_HUB_DIR = MODELS_DIR / "torch_hub"
NOISE_SIGMA_SCALE = 1.6
TILE = 640         # ảnh lớn hơn cạnh này được xử lý theo ô để tiết kiệm RAM
TILE_OVERLAP = 32

METHOD_INFO = {
    "degradation": "noise",
    "baseline": "Gaussian blur + median filter",
    "enhanced": "DRUNet (deep denoiser, deepinv pretrained)",
}


# --------------------------------------------------------------------------- baseline
def baseline_denoise(image: np.ndarray) -> np.ndarray:
    """Baseline cổ điển: Gaussian blur rồi lọc trung vị."""
    gaussian = cv2.GaussianBlur(image, (5, 5), 1.2)
    return cv2.medianBlur(gaussian, 3)


def nlm_denoise(image: np.ndarray, sigma: float | None = None) -> np.ndarray:
    """Non-local Means (cổ điển, mạnh hơn baseline). h tỉ lệ với sigma nhiễu."""
    sigma = estimate_noise_sigma(image) if sigma is None else sigma
    h = float(np.clip(0.9 * sigma, 3, 30))
    return cv2.fastNlMeansDenoisingColored(image, None, h, h, 7, 21)


# --------------------------------------------------------------------------- ước lượng nhiễu
def estimate_noise_sigma(image: np.ndarray) -> float:
    """Ước lượng sigma nhiễu Gauss (thang 0–255) bằng phương pháp Immerkaer (1996)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    response = cv2.filter2D(gray, -1, kernel)[1:-1, 1:-1]
    sigma = math.sqrt(math.pi / 2.0) * np.abs(response).sum() / (6.0 * (w - 2) * (h - 2))
    return float(sigma)


def _target_sigma(image: np.ndarray) -> float:
    forced = os.environ.get("RESTORATION_SIGMA")
    if forced:
        try:
            return float(np.clip(float(forced), 1.0, 100.0))
        except ValueError:
            pass
    # Ảnh nhiễu trong bộ dữ liệu được lưu JPEG nên nhiễu tương quan không gian và Immerkaer
    # đánh giá thấp; hệ số 1.6 được chỉnh trên 8 ảnh noise/ (PSNR trung bình tốt nhất ~ sigma cố định 30).
    return float(np.clip(NOISE_SIGMA_SCALE * estimate_noise_sigma(image), 5.0, 60.0))


# --------------------------------------------------------------------------- DRUNet
_model = None
_model_lock = threading.Lock()


def weights_path():
    return TORCH_HUB_DIR / "checkpoints" / WEIGHTS_NAME


def _load_model():
    global _model
    with _model_lock:
        if _model is not None:
            return _model
        try:
            import torch
            import deepinv as dinv
        except ImportError as error:
            raise PipelineError(
                "model_missing",
                "Thiếu thư viện cho phương pháp phục hồi DRUNet (torch / deepinv). "
                "Chạy: python -m pip install -r python\\requirements.txt",
            ) from error
        try:
            torch.hub.set_dir(str(TORCH_HUB_DIR))
            model = dinv.models.DRUNet(in_channels=3, out_channels=3, pretrained="download", device="cpu")
        except Exception as error:  # mạng lỗi, file hỏng...
            raise PipelineError(
                "model_missing",
                f"Chưa có weights DRUNet ({WEIGHTS_NAME}, ~125 MB) và không tải được. "
                f"Cần mạng ở lần chạy đầu, hoặc chép file vào {weights_path().parent}. "
                f"Có thể đặt RESTORATION_BACKEND=nlm để chạy offline. Chi tiết: {error}",
            ) from error
        _model = model.eval()
        return _model


def _denoise_tensor(model, rgb: np.ndarray, sigma: float) -> np.ndarray:
    import torch

    h, w = rgb.shape[:2]
    pad_h, pad_w = (-h) % 8, (-w) % 8
    padded = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    tensor = torch.from_numpy(padded).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    with torch.no_grad():
        out = model(tensor, sigma / 255.0)
    out = out.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy()
    return out[:h, :w]


def drunet_denoise(image: np.ndarray, sigma: float | None = None) -> np.ndarray:
    """Khử nhiễu bằng DRUNet; ảnh lớn được xử lý theo ô chồng mép."""
    model = _load_model()
    sigma = _target_sigma(image) if sigma is None else float(sigma)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if max(h, w) <= TILE + TILE_OVERLAP:
        result = _denoise_tensor(model, rgb, sigma)
    else:
        result = np.zeros((h, w, 3), np.float32)
        for y in range(0, h, TILE):
            for x in range(0, w, TILE):
                y0, x0 = max(0, y - TILE_OVERLAP), max(0, x - TILE_OVERLAP)
                y1, x1 = min(h, y + TILE + TILE_OVERLAP), min(w, x + TILE + TILE_OVERLAP)
                tile = _denoise_tensor(model, rgb[y0:y1, x0:x1], sigma)
                ye, xe = min(h, y + TILE), min(w, x + TILE)
                result[y:ye, x:xe] = tile[y - y0:ye - y0, x - x0:xe - x0]
    out = np.clip(np.rint(result * 255.0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def enhanced_denoise(image: np.ndarray) -> np.ndarray:
    """Phương pháp nhóm chọn (mặc định DRUNet; RESTORATION_BACKEND=nlm để chạy offline)."""
    backend = os.environ.get("RESTORATION_BACKEND", DEFAULT_BACKEND).strip().lower()
    if backend == "nlm":
        return nlm_denoise(image)
    return drunet_denoise(image)


def restore(image: np.ndarray) -> dict[str, np.ndarray]:
    """Phục hồi ảnh ghép/ảnh đơn. Khoá "restored" là đầu vào của bước 3 và bước 4."""
    return {"baseline": baseline_denoise(image), "restored": enhanced_denoise(image)}


# --------------------------------------------------------------------------- chỉ số
def psnr(reference: np.ndarray, result: np.ndarray) -> float:
    mse = float(np.mean((reference.astype(np.float32) - result.astype(np.float32)) ** 2))
    if mse <= 1e-10:
        return 99.0
    return float(20 * math.log10(255.0 / math.sqrt(mse)))


def ssim(reference: np.ndarray, result: np.ndarray) -> float:
    """SSIM chuẩn (Wang 2004): cửa sổ Gaussian 11x11, sigma 1.5, trung bình trên các kênh màu."""
    ref = reference.astype(np.float64)
    res = result.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(a: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(a, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)

    scores = []
    for channel in range(ref.shape[2] if ref.ndim == 3 else 1):
        x = ref[..., channel] if ref.ndim == 3 else ref
        y = res[..., channel] if res.ndim == 3 else res
        mu_x, mu_y = blur(x), blur(y)
        sigma_x = blur(x * x) - mu_x ** 2
        sigma_y = blur(y * y) - mu_y ** 2
        sigma_xy = blur(x * y) - mu_x * mu_y
        ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
            (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2))
        scores.append(float(ssim_map.mean()))
    return float(np.mean(scores))


# --------------------------------------------------------------------------- so sánh trực quan (mã 16)
def detail_crop_box(image: np.ndarray, size: int = 128) -> tuple[int, int, int]:
    """Chọn vùng size x size nhiều chi tiết nhất (năng lượng gradient lớn nhất) -> (y, x, size).

    Dùng ảnh đã phục hồi để chấm điểm: nhiễu không làm lệch việc chọn vùng. Ảnh nhỏ hơn size thì lấy cả ảnh.
    """
    h, w = image.shape[:2]
    size = max(16, min(size, h, w))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    energy = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    window = cv2.boxFilter(energy, -1, (size, size), normalize=True, borderType=cv2.BORDER_CONSTANT)
    half = size // 2
    inner = window[half:h - size + half + 1, half:w - size + half + 1]
    y, x = np.unravel_index(int(np.argmax(inner)), inner.shape)
    return int(y), int(x), size


def diff_map(reference: np.ndarray, result: np.ndarray) -> np.ndarray:
    """Ảnh sai khác |ảnh sạch - kết quả| (khuếch đại x4, bảng màu INFERNO: tối = sai khác nhỏ)."""
    ref = cv2.resize(reference, (result.shape[1], result.shape[0]))
    d = np.abs(ref.astype(np.int16) - result.astype(np.int16)).max(axis=2)
    return cv2.applyColorMap(np.clip(d * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def _labelled_tile(image: np.ndarray, label: str, tile: int) -> np.ndarray:
    zoomed = cv2.resize(image, (tile, tile), interpolation=cv2.INTER_NEAREST)
    bar = np.full((26, tile, 3), 32, np.uint8)
    cv2.putText(bar, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, zoomed])


def comparison(noisy: np.ndarray, outputs: dict[str, np.ndarray], clean: np.ndarray | None = None,
               crop: int = 128, tile: int = 256) -> dict[str, object]:
    """So sánh ảnh hỏng, baseline và phương pháp nhóm trên CÙNG một vùng, phóng to (mã 16).

    outputs: {"baseline": ..., "restored": ...} (đúng kết quả của restore()).
    Trả về: "crop_strip" (ảnh ghép các ô phóng to, có nhãn), "box" (y, x, size theo toạ độ ảnh)
    và, khi có ảnh sạch cùng tỉ lệ khung, "diff_baseline"/"diff_restored" (ảnh sai khác toàn ảnh).
    Ảnh sạch khác tỉ lệ khung (ví dụ ảnh sạch của một góc nhìn so với ảnh ghép) bị bỏ qua và
    ghi lý do vào "clean_note", vì khi đó so từng điểm ảnh không còn ý nghĩa.
    """
    y, x, size = detail_crop_box(outputs["restored"], crop)
    h, w = noisy.shape[:2]

    def cut(image: np.ndarray) -> np.ndarray:
        if image.shape[:2] != (h, w):
            image = cv2.resize(image, (w, h))
        return image[y:y + size, x:x + size]

    names = [("NOISY", noisy), ("BASELINE", outputs["baseline"]), ("ENHANCED", outputs["restored"])]
    result: dict[str, object] = {"box": (y, x, size)}
    if clean is not None:
        ratio_clean, ratio_noisy = clean.shape[1] / clean.shape[0], w / h
        if abs(ratio_clean / ratio_noisy - 1.0) <= 0.02:
            names.append(("CLEAN", clean))
            result["diff_baseline"] = diff_map(clean, outputs["baseline"])
            result["diff_restored"] = diff_map(clean, outputs["restored"])
        else:
            result["clean_note"] = ("Ảnh sạch không cùng tỉ lệ khung với ảnh đầu vào (ví dụ ảnh sạch của một "
                                    "góc nhìn so với ảnh ghép), nên không vẽ ảnh sai khác.")
    result["crop_strip"] = np.hstack([_labelled_tile(cut(image), label, tile) for label, image in names])
    return result


def evaluate(clean: np.ndarray, outputs: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """So từng ảnh trong outputs với ảnh sạch (ảnh sạch được resize về cùng kích thước)."""
    metrics: dict[str, dict[str, float]] = {}
    for name, image in outputs.items():
        ref = cv2.resize(clean, (image.shape[1], image.shape[0]))
        metrics[name] = {"psnr": psnr(ref, image), "ssim": ssim(ref, image)}
    return metrics
