"""Cho phép test import app, pipeline, scripts từ thư mục python/.

Mặc định test dùng backend "debug-caption" (không cần tải mô hình) và một thư mục dữ liệu tạm,
nên không ghi gì vào python/search_data/. Muốn test với mô hình thật:
    set RETRIEVAL_BACKEND=openclip   (PowerShell: $env:RETRIEVAL_BACKEND="openclip")
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("RETRIEVAL_BACKEND", "debug-caption")
os.environ["RETRIEVAL_DATA_DIR"] = tempfile.mkdtemp(prefix="retrieval_test_")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
