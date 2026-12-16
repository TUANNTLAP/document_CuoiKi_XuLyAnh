"""Web app Flask: chỉ nhận request, gọi API của các module trong python/pipeline/ và lưu kết quả.

QUY ĐỊNH: không viết thuật toán xử lý ảnh trong file này. Thuật toán nằm trong
pipeline/stitching.py (TV1), pipeline/restoration.py + pipeline/depth.py (TV2),
pipeline/retrieval.py (TV3). Xem mục "Quy định làm việc chung" trong README.md ở thư mục gốc.
"""
from __future__ import annotations

import io
import json
import shutil
import sys
import uuid
import zipfile
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file, send_from_directory

APP_ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = APP_ROOT / "results"
sys.path.insert(0, str(APP_ROOT.parent))  # thư mục python/

from pipeline import depth, restoration, retrieval  # noqa: E402
from pipeline.errors import PipelineError  # noqa: E402
from pipeline.paths import COLLECTION_DIR  # noqa: E402
from pipeline.stitching import StitchingError, stitch_images  # noqa: E402

USER_ERRORS = (PipelineError, StitchingError)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 80 * 1024 * 1024


# ----------------------------------------------------------------- tiện ích I/O (không phải thuật toán)
def new_session_dir() -> Path:
    directory = RESULTS_ROOT / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def decode_upload(file_storage) -> np.ndarray:
    data = np.frombuffer(file_storage.read(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise PipelineError("invalid_file", f"Không đọc được file ảnh: {file_storage.filename}")
    if image.ndim == 2:
        raise PipelineError(
            "color_image_required",
            f"Ảnh {file_storage.filename} là ảnh xám; ứng dụng chỉ nhận ảnh màu.",
        )
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Không thể ghi ảnh: {path}")


def error_response(code: str, message: str, status: int = 400):
    return jsonify({"error": {"code": code, "message": message}}), status


def result_url(item: dict) -> str:
    if item.get("origin") == "library":
        return f"/api/library/images/{item['file']}"
    return f"/api/collection/{item['file']}"


def index_session_outputs(session: Path, include_effect: bool) -> dict[str, object]:
    """Thêm ảnh của phiên vào thư viện tìm kiếm. Lỗi ở bước này không làm hỏng cả pipeline."""
    added = []
    targets = [("restored", "restored.jpg")] + ([("effect", "effect.jpg")] if include_effect else [])
    try:
        for kind, name in targets:
            entry = retrieval.add_image(session / name, {"kind": kind, "session": session.name,
                                                         "name": f"{session.name[:8]}_{kind}"})
            added.append({"id": entry["id"], "kind": kind, "indexed": entry["indexed"]})
    except USER_ERRORS as error:
        return {"added": added, "error": {"code": error.code, "message": str(error)}}
    message = None if all(a["indexed"] for a in added) else (
        "Ảnh đã được lưu vào thư viện nhưng chưa mã hoá vì chưa nạp được mô hình; "
        "sẽ tự mã hoá khi mô hình sẵn sàng.")
    return {"added": added, "message": message}


# ----------------------------------------------------------------- routes
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    return jsonify({
        "stitching": "available",
        "restoration": "available",
        "depth": depth.METHOD_INFO["method"],
        "search": retrieval.METHOD_INFO["short"],
        "supported_languages": retrieval.METHOD_INFO["supported_languages"],
        "search_index": retrieval.status(),
    })


@app.get("/api/collection")
def collection():
    return jsonify([{
        "file": record["file"],
        "caption_en": record.get("caption_en", ""),
        "caption_vi": record.get("caption_vi", ""),
        "url": f"/api/collection/{record['file']}",
    } for record in retrieval.list_collection()])


@app.get("/api/collection/<path:filename>")
def collection_image(filename: str):
    return send_from_directory(COLLECTION_DIR, filename)


@app.post("/api/pipeline")
def pipeline():
    files = request.files.getlist("images")
    if not 1 <= len(files) <= 3:
        return error_response("invalid_image_count", "Cần tải từ 1 đến 3 ảnh.")

    session = new_session_dir()
    try:
        # Đọc ảnh tải lên
        uploads: list[np.ndarray] = []
        for index, file_storage in enumerate(files):
            image = decode_upload(file_storage)
            write_image(session / f"upload_{index + 1}.jpg", image)
            uploads.append(image)

        # Bước 1 – căn chỉnh & hợp nhất (TV1)
        reference_index = max(0, min(len(uploads) - 1, int(request.form.get("reference", "1")) - 1))
        stitch = stitch_images(uploads, reference_index=reference_index)
        write_image(session / "panorama.jpg", stitch.panorama)
        write_image(session / "warp_overlay.jpg", stitch.warp_overlay)
        write_image(session / "valid_mask.png", stitch.valid_mask)
        stitch_metadata = stitch.to_dict()
        (session / "stitch_summary.json").write_text(
            json.dumps(stitch_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for pair in stitch.pairs:
            pair_dir = session / f"pair_{pair.source_index + 1}_vs_{pair.reference_index + 1}"
            for name, visualization in pair.visualizations.items():
                write_image(pair_dir / f"{name}.jpg", visualization)
        # Nếu rejected, panorama là ảnh tham chiếu (fallback) – vẫn đi tiếp các bước sau.
        base_image = stitch.panorama

        # Bước 2 – phục hồi (TV2)
        restored_outputs = restoration.restore(base_image)
        restored = restored_outputs["restored"]
        write_image(session / "restored_baseline.jpg", restored_outputs["baseline"])
        write_image(session / "restored.jpg", restored)

        metrics: dict[str, object] = {}
        clean_image = None
        clean_file = request.files.get("clean")
        if clean_file:
            try:
                clean = decode_upload(clean_file)
                clean_image = clean
                evaluated = restoration.evaluate(clean, {"baseline": restored_outputs["baseline"], "enhanced": restored})
                metrics = evaluated
            except (*USER_ERRORS, cv2.error) as error:
                metrics = {"error": str(error)}

        # So sánh trực quan (TV2, mã 16): crop phóng to + ảnh sai khác so với ảnh sạch (nếu có)
        compare = restoration.comparison(base_image, restored_outputs, clean_image)
        write_image(session / "compare_crops.png", compare["crop_strip"])
        compare_files = {"compare_crops": "compare_crops.png"}
        for key in ("diff_baseline", "diff_restored"):
            if key in compare:
                write_image(session / f"{key}.png", compare[key])
                compare_files[key] = f"{key}.png"

        # Bước 3 – chiều sâu (TV2)
        depth_result = depth.estimate_depth(restored)
        depth.save_depth(session / "depth_raw.png", depth_result.depth)
        write_image(session / "depth_map.jpg", depth.depth_to_color(depth_result.depth))
        write_image(session / "foreground_mask.png", depth_result.foreground_mask)
        write_image(session / "object_edges.png", depth_result.edges)

        intensity = max(0.0, min(1.0, float(request.form.get("intensity", "55")) / 100.0))
        effected, soft_mask = depth.apply_effect(restored, depth_result.depth, intensity)
        write_image(session / "effect.jpg", effected)
        write_image(session / "soft_mask.png", soft_mask)

        # Bước 4 – thêm ảnh đã phục hồi (mặc định) và ảnh hiệu ứng (tuỳ chọn) vào chỉ mục tìm kiếm (TV3)
        search_index = index_session_outputs(session, request.form.get("index_effect") in ("1", "true", "on"))

        def relative(name: str) -> str:
            return f"/api/result/{session.name}/{name}"

        response = {
            "session": session.name,
            "stitch": stitch_metadata,
            "stitch_status": stitch.status,
            "stitch_message": stitch.message,
            "images": {
                "panorama": relative("panorama.jpg"),
                "warp_overlay": relative("warp_overlay.jpg"),
                "valid_mask": relative("valid_mask.png"),
                "restored_baseline": relative("restored_baseline.jpg"),
                "restored": relative("restored.jpg"),
                "depth_map": relative("depth_map.jpg"),
                "foreground_mask": relative("foreground_mask.png"),
                "object_edges": relative("object_edges.png"),
                "effect": relative("effect.jpg"),
                "soft_mask": relative("soft_mask.png"),
                **{key: relative(name) for key, name in compare_files.items()},
            },
            "restoration": {
                "baseline": restoration.METHOD_INFO["baseline"],
                "enhanced": restoration.METHOD_INFO["enhanced"],
                "metrics": metrics,
                "crop_box": list(compare["box"]),
                "clean_note": compare.get("clean_note"),
            },
            "depth": {**depth.METHOD_INFO, "intensity": intensity},
            "search_index": search_index,
        }
        (session / "pipeline.json").write_text(
            json.dumps(response, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return jsonify(response)
    except (*USER_ERRORS, cv2.error, ValueError, OSError) as error:
        shutil.rmtree(session, ignore_errors=True)
        return error_response(getattr(error, "code", "processing_error"), str(error))


@app.post("/api/effect")
def effect():
    body = request.get_json(silent=True) or {}
    session_name = str(body.get("session", request.form.get("session", "")))
    intensity = float(body.get("intensity", request.form.get("intensity", 55)))
    session = RESULTS_ROOT / session_name
    restored_path = session / "restored.jpg"
    if not session_name or not restored_path.exists():
        return error_response("missing_session", "Phiên không còn tồn tại.", 404)
    restored = cv2.imread(str(restored_path))
    raw_path = session / "depth_raw.png"
    if raw_path.exists():
        depth_map = depth.load_depth(raw_path)
    else:  # phiên cũ chưa có depth_raw.png
        depth_map = cv2.cvtColor(cv2.imread(str(session / "depth_map.jpg")), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    effected, soft_mask = depth.apply_effect(restored, depth_map, max(0.0, min(1.0, intensity / 100.0)))
    write_image(session / "effect.jpg", effected)
    write_image(session / "soft_mask.png", soft_mask)
    return jsonify({
        "effect": f"/api/result/{session_name}/effect.jpg",
        "soft_mask": f"/api/result/{session_name}/soft_mask.png",
        "intensity": intensity,
    })


@app.post("/api/search")
def search():
    body = request.get_json(silent=True) or {}
    query = str(body.get("query", "")).strip()
    top_k = max(1, min(20, int(body.get("top_k", 5))))
    try:
        results = retrieval.search(query, top_k)
    except USER_ERRORS as error:
        return error_response(error.code, str(error), 503 if error.code == "model_missing" else 400)
    for item in results:
        item["url"] = result_url(item)
    return jsonify({"query": query, "method": retrieval.METHOD_INFO["method"],
                    "supported_languages": retrieval.METHOD_INFO["supported_languages"], "results": results})


@app.get("/api/library/images/<path:filename>")
def library_image(filename: str):
    try:
        path = retrieval.library_file(filename)
    except USER_ERRORS as error:
        return error_response(error.code, str(error), 404)
    return send_file(path)


@app.get("/api/library/export")
def export_library():
    """Xuất bộ sưu tập (ảnh đã thêm + vector) để dựng lại chỉ mục ở lần chạy sau / máy khác."""
    return send_file(io.BytesIO(retrieval.export_archive()), mimetype="application/zip", as_attachment=True,
                     download_name="search_collection.zip")


@app.post("/api/library/import")
def import_library():
    upload = request.files.get("archive")
    if upload is None:
        return error_response("invalid_archive", "Chưa chọn file ZIP bộ sưu tập.")
    try:
        return jsonify(retrieval.import_archive(upload.read()))
    except USER_ERRORS as error:
        return error_response(error.code, str(error))


@app.post("/api/index/rebuild")
def rebuild_index():
    try:
        encoded = retrieval.refresh_index(force=True)
    except USER_ERRORS as error:
        return error_response(error.code, str(error), 503 if error.code == "model_missing" else 400)
    return jsonify({"encoded": encoded, **retrieval.status()})


@app.get("/api/result/<session_name>/<path:filename>")
def result_file(session_name: str, filename: str):
    session = RESULTS_ROOT / session_name
    if not session.exists():
        return error_response("missing_session", "Phiên không còn tồn tại.", 404)
    return send_from_directory(session, filename)


@app.get("/api/export/<session_name>")
def export_session(session_name: str):
    session = RESULTS_ROOT / session_name
    if not session.exists():
        return error_response("missing_session", "Phiên không còn tồn tại.", 404)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zip_handle:
        for path in sorted(session.rglob("*")):
            if path.is_file():
                zip_handle.write(path, path.relative_to(session))
    archive.seek(0)
    return send_file(archive, mimetype="application/zip", as_attachment=True,
                     download_name=f"pipeline_{session_name}.zip")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
