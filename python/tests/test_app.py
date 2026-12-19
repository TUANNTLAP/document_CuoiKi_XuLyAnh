from __future__ import annotations

import io
import re
import sys
import types
import time
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
from app.app import app


def test_ngrok_tunnel_is_opt_in_and_uses_configured_token(monkeypatch):
    server = sys.modules["app.app"]
    monkeypatch.delenv("NGROK_AUTHTOKEN", raising=False)
    assert server.start_ngrok_tunnel(5000) is None

    calls = []
    ngrok = types.SimpleNamespace(
        set_auth_token=lambda token: calls.append(("token", token)),
        connect=lambda **kwargs: (
            calls.append(("connect", kwargs)) or types.SimpleNamespace(
                public_url="https://example.ngrok-free.app"
            )
        ),
    )
    pyngrok = types.ModuleType("pyngrok")
    pyngrok.ngrok = ngrok
    monkeypatch.setitem(sys.modules, "pyngrok", pyngrok)
    monkeypatch.setenv("NGROK_AUTHTOKEN", "test-token")

    assert server.start_ngrok_tunnel(5000) == "https://example.ngrok-free.app"
    assert calls == [
        ("token", "test-token"),
        ("connect", {"addr": 5000, "proto": "http"}),
    ]


def test_status_and_collection_routes():
    client = app.test_client()
    status = client.get("/api/status")
    assert status.status_code == 200
    assert status.get_json()["stitching"] == "available"

    collection = client.get("/api/collection")
    assert collection.status_code == 200
    assert len(collection.get_json()) == 20


def test_search_rejects_empty_query():
    client = app.test_client()
    response = client.post("/api/search", json={"query": "   ", "top_k": 5})
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "empty_query"


def test_search_returns_english_and_vietnamese_captions():
    client = app.test_client()
    response = client.post("/api/search", json={"query": "con meo", "top_k": 5})
    assert response.status_code == 200
    results = response.get_json()["results"]
    assert results
    assert any("mèo" in result["caption_vi"] for result in results)


def test_pipeline_runs_single_color_image_and_exports_files():
    source = ROOT / "pictures" / "input" / "collection" / "c17_cat.jpg"
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    assert image is not None
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok

    client = app.test_client()
    response = client.post(
        "/api/pipeline",
        data={
            "images": (io.BytesIO(encoded.tobytes()), "cat.jpg"),
            "reference": "1",
            "intensity": "55",
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["stitch_status"] == "accepted"
    assert payload["images"]["panorama"].startswith("/api/result/")
    assert payload["images"]["restored"].endswith("restored.jpg")

    effect = client.post(
        "/api/effect",
        json={"session": payload["session"], "intensity": 70},
    )
    assert effect.status_code == 200
    assert effect.get_json()["intensity"] == 70

    export_response = client.get(f"/api/export/{payload['session']}")
    assert export_response.status_code == 200
    assert export_response.mimetype == "application/zip"


def test_pipeline_adds_restored_image_to_search_index_and_library_routes_work():
    source = ROOT / "pictures" / "input" / "collection" / "c05_orange.jpg"
    ok, encoded = cv2.imencode(".jpg", cv2.imread(str(source), cv2.IMREAD_COLOR))
    assert ok
    client = app.test_client()
    before = client.get("/api/status").get_json()["search_index"]["library_images"]

    response = client.post(
        "/api/pipeline",
        data={"images": (io.BytesIO(encoded.tobytes()), "orange.jpg"), "index_effect": "1"},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    added = response.get_json()["search_index"]["added"]
    assert [a["kind"] for a in added] == ["restored", "effect"]
    assert all(a["indexed"] for a in added)
    status = client.get("/api/status").get_json()["search_index"]
    assert status["library_images"] == before + 2

    name = added[0]["id"].split("/", 1)[1]
    assert client.get(f"/api/library/images/{name}").status_code == 200
    assert client.get("/api/library/images/khong_co.jpg").status_code == 404

    exported = client.get("/api/library/export")
    assert exported.status_code == 200 and exported.mimetype == "application/zip"
    imported = client.post("/api/library/import",
                           data={"archive": (io.BytesIO(exported.data), "search_collection.zip")},
                           content_type="multipart/form-data")
    assert imported.status_code == 200 and imported.get_json()["added_images"] == 0
    bad = client.post("/api/library/import", data={"archive": (io.BytesIO(b"abc"), "x.zip")},
                      content_type="multipart/form-data")
    assert bad.status_code == 400 and bad.get_json()["error"]["code"] == "invalid_archive"

    results = client.post("/api/search", json={"query": "a single orange fruit", "top_k": 3}).get_json()["results"]
    assert results[0]["url"].startswith("/api/")


def _encode(path: Path, resize=None) -> bytes:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if resize:
        image = cv2.resize(image, resize)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def test_pipeline_returns_crop_and_diff_images_when_clean_has_same_frame(monkeypatch):
    """Mã 16: có ảnh sạch cùng khung -> crop phóng to + 2 ảnh sai khác; nhãn nêu tên phương pháp thật."""
    monkeypatch.setenv("RESTORATION_BACKEND", "nlm")
    monkeypatch.setenv("DEPTH_BACKEND", "pseudo")
    data = ROOT / "pictures" / "input" / "single"
    client = app.test_client()
    response = client.post("/api/pipeline", content_type="multipart/form-data", data={
        "images": (io.BytesIO(_encode(data / "noise" / "coffee.jpg")), "noisy.jpg"),
        "clean": (io.BytesIO(_encode(data / "clean" / "coffee.jpg")), "clean.jpg"),
    })
    assert response.status_code == 200
    payload = response.get_json()
    for key in ("compare_crops", "diff_baseline", "diff_restored"):
        assert payload["images"][key].endswith(f"{key}.png")
        assert client.get(payload["images"][key]).status_code == 200
    assert len(payload["restoration"]["crop_box"]) == 3
    assert payload["restoration"]["clean_note"] is None
    assert set(payload["restoration"]["metrics"]) == {"baseline", "enhanced"}


def test_pipeline_skips_diff_when_clean_has_other_aspect_ratio(monkeypatch):
    monkeypatch.setenv("RESTORATION_BACKEND", "nlm")
    monkeypatch.setenv("DEPTH_BACKEND", "pseudo")
    data = ROOT / "pictures" / "input" / "single"
    client = app.test_client()
    response = client.post("/api/pipeline", content_type="multipart/form-data", data={
        "images": (io.BytesIO(_encode(data / "noise" / "coffee.jpg")), "noisy.jpg"),
        "clean": (io.BytesIO(_encode(data / "clean" / "coffee.jpg", resize=(300, 300))), "clean.jpg"),
    })
    assert response.status_code == 200
    payload = response.get_json()
    assert "compare_crops" in payload["images"]
    assert "diff_restored" not in payload["images"] and "diff_baseline" not in payload["images"]
    assert payload["restoration"]["clean_note"]


def test_pipeline_refuses_a_second_run_while_busy():
    """Bấm chạy nhiều lần không được tạo nhiều lượt chạy chồng nhau (nguyên nhân app "bị treo")."""
    server = sys.modules["app.app"]
    assert server.USER_SLOT.acquire(blocking=False)
    try:
        response = app.test_client().post("/api/pipeline", data={}, content_type="multipart/form-data")
    finally:
        server.USER_SLOT.release()
    assert response.status_code == 429
    assert response.get_json()["error"]["code"] == "busy"


def test_sample_and_progress_routes():
    client = app.test_client()
    assert client.get("/api/samples/single/noise/coffee.jpg").status_code == 200
    assert client.get("/api/samples/../../README.md").status_code == 404
    assert client.get("/api/progress/khong-co").get_json()["stage"] is None


def test_every_sample_button_points_to_an_existing_image():
    script = (ROOT / "python" / "app" / "static" / "app.js").read_text(encoding="utf-8")
    paths = re.findall(r"'((?:single|scenes)/[^']+\.jpg)'", script)
    assert len(paths) == 7
    client = app.test_client()
    for path in paths:
        assert client.get(f"/api/samples/{path}").status_code == 200, path


def test_steps_can_run_one_by_one_on_the_same_session(monkeypatch):
    """Đề yêu cầu xem kết quả từng bước: chạy riêng từng bước, bước sau dùng đầu ra bước trước."""
    monkeypatch.setenv("RESTORATION_BACKEND", "nlm")
    monkeypatch.setenv("DEPTH_BACKEND", "pseudo")
    client = app.test_client()
    image = _encode(ROOT / "pictures" / "input" / "single" / "noise" / "coffee.jpg")

    def run(**data):
        return client.post("/api/pipeline", content_type="multipart/form-data", data=data)

    first = run(images=(io.BytesIO(image), "a.jpg"), steps="restore").get_json()
    assert first["done"] == ["restore"] and "depth_map" not in first["images"]
    second = run(session=first["session"], steps="depth").get_json()
    assert second["done"] == ["restore", "depth"] and second["images"]["effect"]
    third = run(session=first["session"], steps="index").get_json()
    assert third["done"][-1] == "index" and len(third["search_index"]["added"]) == 1
    again = run(session=first["session"], steps="index").get_json()
    assert again["search_index"] == third["search_index"]


def test_single_step_input_errors():
    client = app.test_client()
    bad = client.post("/api/pipeline", content_type="multipart/form-data",
                      data={"session": "../x", "steps": "depth"})
    assert bad.status_code == 404
    two = client.post("/api/pipeline", content_type="multipart/form-data", data={
        "steps": "restore", "images": [(io.BytesIO(b"a"), "a.jpg"), (io.BytesIO(b"b"), "b.jpg")]})
    assert two.get_json()["error"]["code"] == "invalid_image_count"


def test_single_step_controls_are_exposed_in_the_ui():
    html = (ROOT / "python" / "app" / "templates" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "python" / "app" / "static" / "app.js").read_text(encoding="utf-8")

    assert 'value="step"' in html
    assert 'id="stepButtons"' in html
    assert all(f'data-run="{step}"' in html for step in ("stitch", "restore", "depth", "index"))
    assert "button.setAttribute('aria-disabled'" in script
    assert "$('stepButtons').hidden = mode() !== 'step';" in script


def test_async_pipeline_returns_before_processing_finishes(monkeypatch):
    monkeypatch.setenv("RESTORATION_BACKEND", "nlm")
    image = _encode(ROOT / "pictures" / "input" / "single" / "noise" / "coffee.jpg")
    client = app.test_client()

    accepted = client.post(
        "/api/pipeline",
        content_type="multipart/form-data",
        data={
            "async": "1",
            "job": "async-test-job",
            "steps": "restore",
            "images": (io.BytesIO(image), "a.jpg"),
        },
    )
    assert accepted.status_code == 202
    assert accepted.get_json() == {"accepted": True, "job": "async-test-job"}

    for _ in range(120):
        result = client.get("/api/progress/async-test-job")
        payload = result.get_json()
        if payload["status"] in ("done", "failed"):
            break
        time.sleep(0.5)
    else:
        raise AssertionError("Async pipeline did not finish")

    assert payload["status"] == "done"
    assert "restore" in payload["response"]["done"]
