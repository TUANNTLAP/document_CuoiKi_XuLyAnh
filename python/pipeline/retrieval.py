"""Bước 4 – Tìm ảnh bằng câu mô tả (TV3).

API công khai (giữ nguyên chữ ký khi thay bằng OpenCLIP xlm-roberta-base-ViT-B-32):
    METHOD_INFO: dict[str, object]                  tên phương pháp + ngôn ngữ hỗ trợ
    list_collection() -> list[dict]                 ảnh trong bộ sưu tập {"file", "caption_en", "caption_vi"}
    search(query, top_k) -> list[dict]              [{"file", "score", "caption_en", "caption_vi"}, ...]
                                                    giảm dần theo score; query rỗng -> PipelineError("empty_query")

Dự kiến bổ sung khi dùng CLIP (TV3): add_image(path, meta), save_index(folder), load_index(folder).

Hiện tại: bản tạm do TV1 viết – so khớp chữ với captions.csv (CHƯA đạt yêu cầu dùng mô hình ảnh–văn bản).
"""
from __future__ import annotations

import csv
import math

from .errors import PipelineError
from .paths import CAPTIONS_CSV, COLLECTION_DIR

METHOD_INFO = {
    "method": "caption-text fallback (English + Vietnamese); CLIP/OpenCLIP not installed",
    "short": "caption-text fallback",
    "supported_languages": ["English", "Tiếng Việt"],
}

__all__ = ["METHOD_INFO", "COLLECTION_DIR", "list_collection", "search"]


def list_collection() -> list[dict[str, str]]:
    if not CAPTIONS_CSV.exists():
        return []
    with CAPTIONS_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _tokenize(text: str) -> list[str]:
    normalized = text.lower().replace("-", " ").replace("_", " ")
    return [token for token in "".join(
        char if char.isalnum() else " " for char in normalized
    ).split() if len(token) >= 2]


def _bag(text: str) -> dict[str, int]:
    vector: dict[str, int] = {}
    for token in _tokenize(text):
        vector[token] = vector.get(token, 0) + 1
    return vector


def _cosine(a: dict[str, int], b: dict[str, int]) -> float:
    dot = sum(a[key] * b[key] for key in set(a).intersection(b))
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def search(query: str, top_k: int = 5) -> list[dict[str, object]]:
    if not query or not query.strip():
        raise PipelineError("empty_query", "Câu mô tả không được để trống.")
    query_vector = _bag(query)
    results: list[dict[str, object]] = []
    for record in list_collection():
        caption = f"{record.get('caption_en', '')} {record.get('caption_vi', '')}"
        score = _cosine(query_vector, _bag(caption))
        if score > 0:
            results.append({
                "file": record["file"],
                "caption_en": record.get("caption_en", ""),
                "caption_vi": record.get("caption_vi", ""),
                "score": score,
            })
    results.sort(key=lambda item: float(item["score"]), reverse=True)
    return results[:top_k]
