"""Cắt viền đen của ảnh ghép: hình chữ nhật lớn nhất nằm trọn trong vùng pixel hợp lệ (TV2).

Ảnh ghép sau khi warp có các góc không có dữ liệu (màu đen). Nếu giữ lại, viền đen làm lệch ước lượng
độ sâu và hiệu ứng làm mờ ở bước 3. Module này không đổi thuật toán ghép của bước 1.
"""
from __future__ import annotations

import cv2
import numpy as np


def _largest_rectangle(mask: np.ndarray) -> tuple[int, int, int, int]:
    """(x, y, w, h) của hình chữ nhật toàn True lớn nhất (thuật toán histogram, O(HxW))."""
    height, width = mask.shape
    heights = np.zeros(width, np.int32)
    best, best_area = (0, 0, 0, 0), 0
    for y in range(height):
        heights = np.where(mask[y], heights + 1, 0)
        stack: list[int] = []
        for x in range(width + 1):
            current = heights[x] if x < width else 0
            while stack and heights[stack[-1]] >= current:
                top = int(heights[stack.pop()])
                left = stack[-1] + 1 if stack else 0
                if top * (x - left) > best_area:
                    best_area = top * (x - left)
                    best = (left, y - top + 1, x - left, top)
            stack.append(x)
    return best


def valid_rectangle(valid_mask: np.ndarray, work_size: int = 600) -> tuple[int, int, int, int]:
    """(x, y, w, h) trong toạ độ ảnh gốc; mọi pixel bên trong đều hợp lệ (mask > 0)."""
    height, width = valid_mask.shape[:2]
    binary = (valid_mask > 0).astype(np.float32)
    if binary.all():
        return 0, 0, width, height
    scale = min(1.0, work_size / max(height, width))
    small_w, small_h = max(1, int(width * scale)), max(1, int(height * scale))
    small = cv2.resize(binary, (small_w, small_h), interpolation=cv2.INTER_AREA) >= 1.0 - 1e-6
    x, y, w, h = _largest_rectangle(small)
    x0, y0 = int(np.ceil(x * width / small_w)), int(np.ceil(y * height / small_h))
    x1, y1 = int(np.floor((x + w) * width / small_w)), int(np.floor((y + h) * height / small_h))
    return x0, y0, max(0, x1 - x0), max(0, y1 - y0)


def crop_to_valid(image: np.ndarray, valid_mask: np.ndarray, min_keep: float = 0.4) -> np.ndarray:
    """Ảnh đã cắt viền. Giữ nguyên ảnh nếu phần còn lại quá nhỏ (dưới `min_keep` diện tích)."""
    x, y, w, h = valid_rectangle(valid_mask)
    if w * h < min_keep * image.shape[0] * image.shape[1]:
        return image
    return image[y:y + h, x:x + w].copy()
