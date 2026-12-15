"""Đường dẫn dùng chung cho mọi module trong pipeline/.

Không tự ghép đường dẫn bằng Path(__file__).parent... trong module mới; import từ đây.
"""
from __future__ import annotations

import os
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parents[1]   # <repo>/python
ROOT = PYTHON_DIR.parent                            # <repo>
PICTURES = ROOT / "pictures"
INPUT_DIR = PICTURES / "input"
COLLECTION_DIR = INPUT_DIR / "collection"
CAPTIONS_CSV = COLLECTION_DIR / "captions.csv"
PICTURE_RESULTS = PICTURES / "results"
MODELS_DIR = PYTHON_DIR / "models"   # weights tải về (không đưa lên git)
# Thư viện ảnh + chỉ mục tìm kiếm của bước 4 (đổi được bằng biến môi trường RETRIEVAL_DATA_DIR)
SEARCH_DATA_DIR = Path(os.environ.get("RETRIEVAL_DATA_DIR") or (PYTHON_DIR / "search_data"))
