"""Cho phép test import app, pipeline, scripts từ thư mục python/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
