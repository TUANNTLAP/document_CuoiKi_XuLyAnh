"""Test bước 4 (TV3): chỉ mục, tìm kiếm, lưu/nạp lại, xuất/nhập bộ sưu tập.

Dùng DebugCaptionEncoder để chạy nhanh, không cần mô hình. Kiểm tra mô hình thật bằng
python/scripts/eval_retrieval.py.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline import retrieval
from pipeline.errors import PipelineError
from pipeline.retrieval import DebugCaptionEncoder, ImageIndex


@pytest.fixture()
def index(tmp_path) -> ImageIndex:
    return ImageIndex(DebugCaptionEncoder(), tmp_path / "data")


def make_image(path: Path, color=(30, 60, 200)) -> Path:
    image = np.zeros((64, 96, 3), np.uint8)
    image[:] = color
    cv2.imwrite(str(path), image)
    return path


def test_search_ranks_matching_collection_image_first(index):
    for query in ("a tabby cat", "con mèo mướp", "con meo muop"):
        results = index.search(query, top_k=3)
        assert results[0]["file"] == "c17_cat.jpg", query
        assert results[0]["origin"] == "collection"
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)
        assert "path" not in results[0]


def test_empty_query_is_rejected(index):
    for query in ("", "   "):
        with pytest.raises(PipelineError) as error:
            index.search(query)
        assert error.value.code == "empty_query"


def test_add_image_goes_to_library_and_is_searchable(index, tmp_path):
    source = make_image(tmp_path / "restored.jpg")
    entry = index.add_image(source, {"kind": "restored", "session": "abc123", "caption": "a red sports car"})
    assert entry["indexed"] is True and entry["id"].startswith("library/")
    assert (index.images_dir / entry["file"]).exists()
    top = index.search("red sports car", top_k=1)[0]
    assert top["origin"] == "library" and top["kind"] == "restored" and top["session"] == "abc123"
    assert index.stats()["library_images"] == 1


def test_add_image_rejects_non_image(index, tmp_path):
    text = tmp_path / "note.txt"
    text.write_text("x")
    with pytest.raises(PipelineError) as error:
        index.add_image(text)
    assert error.value.code == "invalid_file"


def test_index_is_reloaded_after_restart_without_reencoding(tmp_path):
    data = tmp_path / "data"
    first = ImageIndex(DebugCaptionEncoder(), data)
    first.add_image(make_image(tmp_path / "a.jpg"), {"caption": "snowy mountain"})
    count = first.stats()["indexed"]
    assert count == 21  # 20 ảnh bộ sưu tập + 1 ảnh thư viện

    encoder = DebugCaptionEncoder()
    second = ImageIndex(encoder, data)  # mô phỏng khởi động lại app
    assert second.refresh() == 0 and encoder.image_calls == 0
    assert second.search("snowy mountain", top_k=1)[0]["origin"] == "library"


def test_index_from_other_model_is_discarded(tmp_path):
    data = tmp_path / "data"
    ImageIndex(DebugCaptionEncoder(), data).refresh()
    info_path = data / "index" / "debug-caption" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["model"] = "another model"
    info_path.write_text(json.dumps(info), encoding="utf-8")
    encoder = DebugCaptionEncoder()
    assert ImageIndex(encoder, data).refresh() == 20 and encoder.image_calls == 20


def test_removed_library_image_leaves_index(index, tmp_path):
    entry = index.add_image(make_image(tmp_path / "b.jpg"), {"caption": "blue boat"})
    (index.images_dir / entry["file"]).unlink()
    index.refresh()
    assert entry["id"] not in index.vectors


def test_export_import_roundtrip_reuses_vectors(index, tmp_path):
    index.add_image(make_image(tmp_path / "c.jpg"), {"caption": "ancient stone bridge"})
    archive = index.export_archive()
    names = zipfile.ZipFile(io.BytesIO(archive)).namelist()
    assert "manifest.json" in names and "library/library.json" in names
    assert any(n.startswith("library/images/") for n in names)

    encoder = DebugCaptionEncoder()
    other = ImageIndex(encoder, tmp_path / "other")
    report = other.import_archive(archive)
    assert report["added_images"] == 1
    assert encoder.image_calls == 0  # mọi vector (bộ sưu tập + thư viện) lấy lại từ ZIP, không mã hoá lại
    assert other.search("ancient stone bridge", top_k=1)[0]["origin"] == "library"
    assert other.import_archive(archive)["added_images"] == 0  # nhập lại không bị trùng


def test_import_rejects_invalid_archives(index):
    with pytest.raises(PipelineError) as error:
        index.import_archive(b"not a zip")
    assert error.value.code == "invalid_archive"

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("manifest.json", "{}")
        archive.writestr("library/library.json", json.dumps([{"file": "../../evil.jpg"}]))
        archive.writestr("library/images/evil.jpg", b"x")
        archive.writestr("../../evil.jpg", b"x")
    report = index.import_archive(buffer.getvalue())
    assert report["added_images"] == 1
    assert (index.images_dir / "evil.jpg").exists()
    assert not (index.data_dir.parent / "evil.jpg").exists()


def test_library_file_blocks_path_traversal():
    with pytest.raises(PipelineError):
        retrieval.library_file("../../../README.md")


def test_openclip_reports_missing_model_clearly():
    pytest.importorskip("numpy")
    try:
        import open_clip  # noqa: F401
        import torch  # noqa: F401
        pytest.skip("open_clip đã cài – dùng scripts/eval_retrieval.py để kiểm tra mô hình thật")
    except ImportError:
        pass
    encoder = retrieval.OpenClipEncoder()
    with pytest.raises(PipelineError) as error:
        encoder.encode_texts(["a cat"])
    assert error.value.code == "model_missing"
    assert encoder.info()["supported_languages"] == ["Tiếng Việt", "English"]


def test_unknown_backend_is_rejected():
    with pytest.raises(PipelineError) as error:
        retrieval.make_encoder("nope")
    assert error.value.code == "invalid_backend"
