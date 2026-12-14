from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
from app.app import app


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
