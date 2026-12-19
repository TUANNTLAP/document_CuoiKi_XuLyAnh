"""Web app Flask: chỉ nhận request, gọi API của các module trong python/pipeline/ và lưu kết quả.

QUY ĐỊNH: không viết thuật toán xử lý ảnh trong file này. Thuật toán nằm trong
pipeline/stitching.py (TV1), pipeline/restoration.py + pipeline/depth.py (TV2),
pipeline/retrieval.py (TV3). Xem mục "Quy định làm việc chung" trong README.md ở thư mục gốc.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import sys
import threading
import uuid
import zipfile
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file, send_from_directory
from werkzeug.datastructures import FileStorage

APP_ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = APP_ROOT / "results"
sys.path.insert(0, str(APP_ROOT.parent))  # thư mục python/

from pipeline import cropping, depth, restoration, retrieval  # noqa: E402
from pipeline.errors import PipelineError  # noqa: E402
from pipeline.paths import COLLECTION_DIR  # noqa: E402
from pipeline.stitching import StitchingError, stitch_images  # noqa: E402

USER_ERRORS = (PipelineError, StitchingError)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 80 * 1024 * 1024

USER_SLOT = threading.Lock()      # chỉ một lượt pipeline của người dùng tại một thời điểm
COMPUTE_LOCK = threading.Lock()   # pipeline và việc nạp mô hình lúc khởi động không chạy chồng nhau
MODELS_READY = threading.Event()
MODELS_READY.set()
PROGRESS: dict[str, int] = {}     # job id -> bước đang chạy (0 chờ, 1..4)
JOBS: dict[str, dict[str, object]] = {}
SAMPLES_ROOT = APP_ROOT.parents[1] / "pictures" / "input"


def set_stage(job: str, stage: int) -> None:
    if job:
        PROGRESS[job] = stage


def warm_up() -> None:
    """Nạp sẵn mô hình bước 2–4 khi mở app để lượt chạy đầu không phải chờ thêm."""
    def load_restoration_and_depth():
        sample = np.full((64, 64, 3), 128, np.uint8)
        depth.estimate_depth(restoration.restore(sample)["restored"])

    def load_search():
        retrieval.get_index().encoder.encode_texts(["warm up"])

    try:
        with COMPUTE_LOCK:
            for load in (load_restoration_and_depth, load_search):
                try:
                    load()
                except Exception as error:  # thiếu mô hình: pipeline sẽ báo lỗi rõ ràng khi chạy
                    print(f"Chưa nạp sẵn được mô hình: {error}")
    finally:
        MODELS_READY.set()
        print("Mô hình đã nạp, ứng dụng sẵn sàng.", flush=True)


def start_ngrok_tunnel(port: int) -> str | None:
    """Mở URL HTTPS công khai khi người chạy đã cấu hình NGROK_AUTHTOKEN."""
    token = os.environ.get("NGROK_AUTHTOKEN")
    if not token:
        return None

    try:
        from pyngrok import ngrok
    except ImportError as error:
        raise RuntimeError(
            "Đã đặt NGROK_AUTHTOKEN nhưng chưa cài pyngrok. "
            "Cài bằng: python -m pip install pyngrok"
        ) from error

    ngrok.set_auth_token(token)
    return ngrok.connect(addr=port, proto="http").public_url


@app.get("/api/samples/<path:filename>")
def sample_image(filename: str):
    return send_from_directory(SAMPLES_ROOT, filename)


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


@app.get("/api/progress/<job>")
def progress(job: str):
    result = JOBS.get(job)
    if result:
        return jsonify({
            "stage": PROGRESS.get(job),
            "warming": not MODELS_READY.is_set(),
            "status": result["status"],
            "response": result.get("response"),
            "http_status": result.get("http_status", 200),
        })
    return jsonify({"stage": PROGRESS.get(job), "warming": not MODELS_READY.is_set()})


@app.post("/api/pipeline")
def pipeline():
    if request.form.get("async") == "1":
        if not USER_SLOT.acquire(blocking=False):
            return error_response("busy", "Máy đang xử lý lượt trước. Vui lòng đợi lượt đó xong rồi chạy lại.", 429)

        job = request.form.get("job", "")[:64] or uuid.uuid4().hex
        set_stage(job, 0)
        JOBS[job] = {"status": "running", "response": None, "http_status": 200}

        form = request.form.to_dict(flat=True)
        files = {}
        for name in request.files:
            files[name] = [
                {
                    "name": upload.filename,
                    "content": upload.read(),
                    "content_type": upload.mimetype,
                }
                for upload in request.files.getlist(name)
            ]

        def run_async():
            try:
                with app.app_context():
                    data = {key: value for key, value in form.items()}
                    for name, uploads in files.items():
                        data[name] = [
                            FileStorage(
                                stream=io.BytesIO(upload["content"]),
                                filename=upload["name"],
                                content_type=upload["content_type"],
                            )
                            for upload in uploads
                        ]
                    with app.test_request_context("/api/pipeline", method="POST", data=data):
                        set_stage(job, 0)
                        with COMPUTE_LOCK:
                            response = run_pipeline(job)
                        status_code = getattr(response, "status_code", 200)
                        payload = response.get_json(silent=True) if hasattr(response, "get_json") else None
                        JOBS[job] = {
                            "status": "failed" if status_code >= 400 else "done",
                            "response": payload,
                            "http_status": status_code,
                        }
            except Exception as error:
                JOBS[job] = {
                    "status": "failed",
                    "response": {"error": {"code": "processing_error", "message": str(error)}},
                    "http_status": 500,
                }
            finally:
                PROGRESS.pop(job, None)
                USER_SLOT.release()

        threading.Thread(target=run_async, daemon=True, name=f"pipeline-{job}").start()
        return jsonify({"accepted": True, "job": job}), 202

    # Mỗi lúc chỉ xử lý một lượt: nhiều lượt chạy chồng trên CPU chậm hơn hàng chục lần (trông như treo).
    if not USER_SLOT.acquire(blocking=False):
        return error_response("busy", "Máy đang xử lý lượt trước. Vui lòng đợi lượt đó xong rồi chạy lại.", 429)
    job = request.form.get("job", "")[:64]
    try:
        set_stage(job, 0)  # chờ nạp mô hình (nếu đang khởi động)
        with COMPUTE_LOCK:
            return run_pipeline(job)
    finally:
        PROGRESS.pop(job, None)
        USER_SLOT.release()


ALL_STEPS = ("stitch", "restore", "depth", "index")


def run_pipeline(job: str):
    """Chạy các bước được chọn (`steps`, mặc định cả 4). Có `session` thì nối tiếp kết quả đã có."""
    steps = [s for s in request.form.get("steps", ",".join(ALL_STEPS)).split(",") if s in ALL_STEPS]
    if not steps:
        return error_response("invalid_step", "Chưa chọn bước xử lý nào.")
    previous = request.form.get("session", "")
    files = request.files.getlist("images")

    if previous:
        session = RESULTS_ROOT / previous
        if not re.fullmatch(r"[0-9a-f]{32}", previous) or not (session / "pipeline.json").exists():
            return error_response("missing_session", "Phiên không còn tồn tại.", 404)
        state = json.loads((session / "pipeline.json").read_text(encoding="utf-8"))
    else:
        if not 1 <= len(files) <= 3:
            return error_response("invalid_image_count", "Cần tải từ 1 đến 3 ảnh.")
        if "stitch" not in steps and len(files) != 1:
            return error_response("invalid_image_count", "Chạy riêng bước này chỉ nhận 1 ảnh.")
        session = new_session_dir()
        state = {"session": session.name, "done": [], "images": {}}

    try:
        if not previous:
            uploads: list[np.ndarray] = []
            for index, file_storage in enumerate(files):
                image = decode_upload(file_storage)
                write_image(session / f"upload_{index + 1}.jpg", image)
                uploads.append(image)
            write_image(session / "panorama.jpg", uploads[0])  # đầu vào bước 2 nếu bỏ qua bước ghép
            state["images"]["input"] = result_path(session, "upload_1.jpg")
            state["images"]["panorama"] = result_path(session, "panorama.jpg")
        elif "stitch" in steps:
            return error_response("invalid_step", "Bước ghép ảnh cần tải ảnh lên trong phiên mới.")

        if "stitch" in steps:
            set_stage(job, 1)
            step_stitch(session, state, uploads)
        if "restore" in steps:
            set_stage(job, 2)
            step_restore(session, state)
        if "depth" in steps:
            set_stage(job, 3)
            step_depth(session, state)
        if "index" in steps:
            set_stage(job, 4)
            step_index(session, state)

        (session / "pipeline.json").write_text(
            json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return jsonify(state)
    except (*USER_ERRORS, cv2.error, ValueError, OSError) as error:
        if not previous:
            shutil.rmtree(session, ignore_errors=True)
        return error_response(getattr(error, "code", "processing_error"), str(error))


def result_path(session: Path, name: str) -> str:
    return f"/api/result/{session.name}/{name}"


def mark_done(state: dict, step: str) -> None:
    if step not in state["done"]:
        state["done"].append(step)


def step_stitch(session: Path, state: dict, uploads: list[np.ndarray]) -> None:
    """Bước 1 – căn chỉnh & hợp nhất (TV1); cắt viền đen của ảnh ghép (TV2)."""
    reference_index = max(0, min(len(uploads) - 1, int(request.form.get("reference", "1")) - 1))
    stitch = stitch_images(uploads, reference_index=reference_index)
    panorama = stitch.panorama
    if len(uploads) > 1 and request.form.get("crop", "1") != "0":
        panorama = cropping.crop_to_valid(stitch.panorama, stitch.valid_mask)
    write_image(session / "panorama.jpg", panorama)  # nếu rejected: ảnh tham chiếu (fallback)
    write_image(session / "panorama_full.jpg", stitch.panorama)
    write_image(session / "warp_overlay.jpg", stitch.warp_overlay)
    write_image(session / "valid_mask.png", stitch.valid_mask)
    metadata = stitch.to_dict()
    (session / "stitch_summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pairs = []
    for pair in stitch.pairs:
        folder = f"pair_{pair.source_index + 1}_vs_{pair.reference_index + 1}"
        for name, visualization in pair.visualizations.items():
            write_image(session / folder / f"{name}.jpg", visualization)
        pairs.append({name: result_path(session, f"{folder}/{name}.jpg") for name in pair.visualizations})
    state.update(stitch=metadata, stitch_status=stitch.status, stitch_message=stitch.message, pair_images=pairs)
    state["images"].update({
        name: result_path(session, file) for name, file in (
            ("panorama", "panorama.jpg"), ("panorama_full", "panorama_full.jpg"),
            ("warp_overlay", "warp_overlay.jpg"), ("valid_mask", "valid_mask.png"))
    })
    mark_done(state, "stitch")


def step_restore(session: Path, state: dict) -> None:
    """Bước 2 – phục hồi và so sánh trực quan (TV2)."""
    base_image = cv2.imread(str(session / "panorama.jpg"))
    outputs = restoration.restore(base_image)
    write_image(session / "restored_baseline.jpg", outputs["baseline"])
    write_image(session / "restored.jpg", outputs["restored"])

    metrics: dict[str, object] = {}
    clean_image = None
    clean_file = request.files.get("clean")
    if clean_file:
        try:
            clean_image = decode_upload(clean_file)
            metrics = restoration.evaluate(
                clean_image, {"baseline": outputs["baseline"], "enhanced": outputs["restored"]})
        except (*USER_ERRORS, cv2.error) as error:
            metrics = {"error": str(error)}

    compare = restoration.comparison(base_image, outputs, clean_image)  # mã 16
    write_image(session / "compare_crops.png", compare["crop_strip"])
    files = {"restored_baseline": "restored_baseline.jpg", "restored": "restored.jpg",
             "compare_crops": "compare_crops.png"}
    for key in ("diff_baseline", "diff_restored"):
        if key in compare:
            write_image(session / f"{key}.png", compare[key])
            files[key] = f"{key}.png"
    state["images"].update({key: result_path(session, name) for key, name in files.items()})
    state["restoration"] = {
        "baseline": restoration.METHOD_INFO["baseline"],
        "enhanced": restoration.METHOD_INFO["enhanced"],
        "metrics": metrics,
        "crop_box": list(compare["box"]),
        "clean_note": compare.get("clean_note"),
    }
    mark_done(state, "restore")


def step_depth(session: Path, state: dict) -> None:
    """Bước 3 – chiều sâu (TV2). Chạy riêng thì dùng thẳng ảnh tải lên."""
    source = session / "restored.jpg"
    if "restore" not in state["done"]:
        write_image(source, cv2.imread(str(session / "panorama.jpg")))
        state["images"]["restored"] = result_path(session, "restored.jpg")
    restored = cv2.imread(str(source))
    result = depth.estimate_depth(restored)
    depth.save_depth(session / "depth_raw.png", result.depth)
    write_image(session / "depth_map.jpg", depth.depth_to_color(result.depth))
    write_image(session / "foreground_mask.png", result.foreground_mask)
    write_image(session / "object_edges.png", result.edges)
    intensity = max(0.0, min(1.0, float(request.form.get("intensity", "55")) / 100.0))
    effected, soft_mask = depth.apply_effect(restored, result.depth, intensity)
    write_image(session / "effect.jpg", effected)
    write_image(session / "soft_mask.png", soft_mask)
    state["images"].update({
        key: result_path(session, name) for key, name in (
            ("depth_map", "depth_map.jpg"), ("foreground_mask", "foreground_mask.png"),
            ("object_edges", "object_edges.png"), ("effect", "effect.jpg"), ("soft_mask", "soft_mask.png"))
    })
    state["depth"] = {**depth.METHOD_INFO, "intensity": intensity}
    mark_done(state, "depth")


def step_index(session: Path, state: dict) -> None:
    """Bước 4 – thêm ảnh đã phục hồi (và tuỳ chọn ảnh hiệu ứng) vào chỉ mục tìm kiếm (TV3)."""
    if "index" in state["done"]:
        return  # không thêm trùng khi bấm lại
    if not (session / "restored.jpg").exists():
        raise PipelineError("invalid_step", "Cần chạy bước phục hồi trước khi lưu vào thư viện.")
    include_effect = request.form.get("index_effect") in ("1", "true", "on") and (session / "effect.jpg").exists()
    state["search_index"] = index_session_outputs(session, include_effect)
    mark_done(state, "index")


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
    # Không bật debug: bộ tự nạp lại sẽ khởi động lại máy chủ giữa lượt chạy khi mã nguồn thay đổi.
    port = int(os.environ.get("PORT", "5000"))
    public_url = start_ngrok_tunnel(port)
    MODELS_READY.clear()
    threading.Thread(target=warm_up, daemon=True).start()
    print(f"Truy cập ứng dụng: {public_url or f'http://127.0.0.1:{port}'}", flush=True)
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
