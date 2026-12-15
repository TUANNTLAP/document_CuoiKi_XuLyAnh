from __future__ import annotations

import csv
import io
import json
import math
import shutil
import sys
import uuid
import zipfile
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file, send_from_directory


ROOT = Path(__file__).resolve().parents[2]  # thư mục gốc repository
PICTURES = ROOT / "pictures"
APP_ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = APP_ROOT / "results"
COLLECTION_DIR = PICTURES / "input" / "collection"
CAPTIONS_CSV = COLLECTION_DIR / "captions.csv"

sys.path.insert(0, str(ROOT / "python"))
from pipeline.stitching import StitchingError, load_images, stitch_images


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 80 * 1024 * 1024


def new_session_dir() -> Path:
    directory = RESULTS_ROOT / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def decode_upload(file_storage) -> np.ndarray:
    data = np.frombuffer(file_storage.read(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise StitchingError("invalid_file", f"Không đọc được file ảnh: {file_storage.filename}")
    if image.ndim == 2:
        raise StitchingError(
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


def baseline_denoise(image: np.ndarray) -> np.ndarray:
    # Classical baseline: Gaussian blur followed by median filtering.
    gaussian = cv2.GaussianBlur(image, (5, 5), 1.2)
    return cv2.medianBlur(gaussian, 3)


def enhanced_denoise(image: np.ndarray) -> np.ndarray:
    # Selected method: color-preserving non-local means denoising.
    return cv2.fastNlMeansDenoisingColored(image, None, 7, 7, 7, 21)


def psnr(reference: np.ndarray, result: np.ndarray) -> float:
    mse = float(np.mean((reference.astype(np.float32) - result.astype(np.float32)) ** 2))
    if mse <= 1e-10:
        return 99.0
    return float(20 * math.log10(255.0 / math.sqrt(mse)))


def ssim(reference: np.ndarray, result: np.ndarray) -> float:
    ref = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY).astype(np.float64)
    res = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY).astype(np.float64)
    mu_x, mu_y = ref.mean(), res.mean()
    sigma_x = ((ref - mu_x) ** 2).mean()
    sigma_y = ((res - mu_y) ** 2).mean()
    sigma_xy = ((ref - mu_x) * (res - mu_y)).mean()
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2) /
                 ((mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)))


def estimate_relative_depth(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Offline relative-depth fallback: large clear objects are considered nearer."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    contrast = cv2.Laplacian(gray, cv2.CV_32F)
    contrast = cv2.GaussianBlur(np.abs(contrast), (21, 21), 8)
    contrast = cv2.normalize(contrast, None, 0, 1, cv2.NORM_MINMAX)

    l_channel = lab[:, :, 0].astype(np.float32) / 255.0
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32) / 255.0
    depth = cv2.addWeighted(contrast, 0.55, saturation, 0.25, 0)
    depth = cv2.addWeighted(depth, 1.0, l_channel, 0.20, 0)
    depth = cv2.GaussianBlur(depth, (31, 31), 7)
    depth = cv2.normalize(depth, None, 0, 1, cv2.NORM_MINMAX)

    threshold = float(np.quantile(depth, 0.58))
    foreground = (depth >= threshold).astype(np.uint8) * 255
    foreground = cv2.GaussianBlur(foreground, (0, 0), 7)
    foreground = cv2.normalize(foreground, None, 0, 255, cv2.NORM_MINMAX)
    edges = cv2.Canny((depth * 255).astype(np.uint8), 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    return depth, foreground, edges


def apply_depth_effect(image: np.ndarray, depth: np.ndarray, intensity: float) -> tuple[np.ndarray, np.ndarray]:
    blur_amount = max(3, int(round(3 + intensity * 19)))
    if blur_amount % 2 == 0:
        blur_amount += 1
    blurred = cv2.GaussianBlur(image, (blur_amount, blur_amount), 0)
    focus = np.clip(depth, 0.0, 1.0)
    focus = cv2.GaussianBlur(focus, (21, 21), 6)
    threshold = float(np.quantile(focus, 0.58))
    soft_mask = np.clip((threshold + 0.30 - focus) / 0.30, 0.0, 1.0)
    soft_mask = cv2.GaussianBlur(soft_mask, (0, 0), 5)
    alpha = soft_mask[:, :, None] * intensity
    effected = (image.astype(np.float32) * (1 - alpha) + blurred.astype(np.float32) * alpha)
    return np.clip(effected, 0, 255).astype(np.uint8), (soft_mask * 255).astype(np.uint8)


def load_captions() -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    if not CAPTIONS_CSV.exists():
        return records
    with CAPTIONS_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            records.append(row)
    return records


def tokenize(text: str) -> list[str]:
    normalized = text.lower().replace("-", " ").replace("_", " ")
    return [token for token in "".join(
        char if char.isalnum() else " " for char in normalized
    ).split() if len(token) >= 2]


def cosine(a: dict[str, int], b: dict[str, int]) -> float:
    shared = set(a).intersection(b)
    dot = sum(a[key] * b[key] for key in shared)
    norm_a = math.sqrt(sum(value * value for value in a.values()))
    norm_b = math.sqrt(sum(value * value for value in b.values()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def search_captions(query: str, top_k: int = 5) -> tuple[list[dict[str, object]], str]:
    if not query or not query.strip():
        raise StitchingError("empty_query", "Câu mô tả không được để trống.")
    query_vector: dict[str, int] = {}
    for token in tokenize(query):
        query_vector[token] = query_vector.get(token, 0) + 1

    results: list[dict[str, object]] = []
    for record in load_captions():
        caption = f"{record.get('caption_en', '')} {record.get('caption_vi', '')}"
        vector: dict[str, int] = {}
        for token in tokenize(caption):
            vector[token] = vector.get(token, 0) + 1
        score = cosine(query_vector, vector)
        if score > 0:
            results.append({
                "file": record["file"],
                "caption_en": record.get("caption_en", ""),
                "caption_vi": record.get("caption_vi", ""),
                "score": score,
                "url": f"/api/collection/{record['file']}",
            })
    results.sort(key=lambda item: float(item["score"]), reverse=True)
    return results[:top_k], "caption-text fallback (English + Vietnamese); CLIP/OpenCLIP not installed"


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    return jsonify({
        "stitching": "available",
        "restoration": "available",
        "depth": "pseudo-depth fallback",
        "search": "caption-text fallback",
        "supported_languages": ["English", "Tiếng Việt"],
    })


@app.get("/api/collection")
def collection():
    records = load_captions()
    return jsonify([{
        "file": record["file"],
        "caption_en": record.get("caption_en", ""),
        "caption_vi": record.get("caption_vi", ""),
        "url": f"/api/collection/{record['file']}",
    } for record in records])


@app.get("/api/collection/<path:filename>")
def collection_image(filename: str):
    return send_from_directory(COLLECTION_DIR, filename)


@app.post("/api/pipeline")
def pipeline():
    files = request.files.getlist("images")
    if not 1 <= len(files) <= 3:
        return jsonify({"error": {"code": "invalid_image_count", "message": "Cần tải từ 1 đến 3 ảnh."}}), 400

    session = new_session_dir()
    try:
        uploads: list[np.ndarray] = []
        for index, file_storage in enumerate(files):
            image = decode_upload(file_storage)
            upload_path = session / f"upload_{index + 1}.jpg"
            write_image(upload_path, cv2.cvtColor(image, cv2.COLOR_BGRA2BGR) if image.ndim == 3 and image.shape[2] == 4 else image)
            uploads.append(image)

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
            pair_dir.mkdir(parents=True, exist_ok=True)
            for name, visualization in pair.visualizations.items():
                write_image(pair_dir / f"{name}.jpg", visualization)

        if stitch.accepted:
            base_image = stitch.panorama
        else:
            base_image = stitch.panorama

        baseline = baseline_denoise(base_image)
        enhanced = enhanced_denoise(base_image)
        write_image(session / "restored_baseline.jpg", baseline)
        write_image(session / "restored.jpg", enhanced)

        clean_file = request.files.get("clean")
        metrics: dict[str, object] = {}
        if clean_file:
            try:
                clean = decode_upload(clean_file)
                clean = cv2.resize(clean, (enhanced.shape[1], enhanced.shape[0]))
                metrics = {
                    "baseline": {"psnr": psnr(clean, baseline), "ssim": ssim(clean, baseline)},
                    "enhanced": {"psnr": psnr(clean, enhanced), "ssim": ssim(clean, enhanced)},
                }
            except (StitchingError, cv2.error) as error:
                metrics = {"error": str(error)}

        depth, foreground, edges = estimate_relative_depth(enhanced)
        depth_visual = cv2.applyColorMap((depth * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
        write_image(session / "depth_map.jpg", depth_visual)
        write_image(session / "foreground_mask.png", foreground)
        write_image(session / "object_edges.png", edges)

        intensity = float(request.form.get("intensity", "55"))
        intensity = max(0.0, min(1.0, intensity / 100.0))
        effected, soft_mask = apply_depth_effect(enhanced, depth, intensity)
        write_image(session / "effect.jpg", effected)
        write_image(session / "soft_mask.png", soft_mask)

        def relative(path: Path) -> str:
            return f"/api/result/{session.name}/{path.name}"

        response = {
            "session": session.name,
            "stitch": stitch_metadata,
            "stitch_status": stitch.status,
            "stitch_message": stitch.message,
            "images": {
                "panorama": relative(session / "panorama.jpg"),
                "warp_overlay": relative(session / "warp_overlay.jpg"),
                "valid_mask": relative(session / "valid_mask.png"),
                "restored_baseline": relative(session / "restored_baseline.jpg"),
                "restored": relative(session / "restored.jpg"),
                "depth_map": relative(session / "depth_map.jpg"),
                "foreground_mask": relative(session / "foreground_mask.png"),
                "object_edges": relative(session / "object_edges.png"),
                "effect": relative(session / "effect.jpg"),
                "soft_mask": relative(session / "soft_mask.png"),
            },
            "restoration": {
                "baseline": "Gaussian blur + median filter",
                "enhanced": "Fast Non-local Means denoising",
                "metrics": metrics,
            },
            "depth": {
                "method": "Offline pseudo-depth fallback",
                "model_status": "MiDaS/Depth Anything weights are optional and not bundled",
                "intensity": intensity,
            },
        }
        (session / "pipeline.json").write_text(
            json.dumps(response, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return jsonify(response)
    except (StitchingError, cv2.error, ValueError, OSError) as error:
        shutil.rmtree(session, ignore_errors=True)
        code = getattr(error, "code", "processing_error")
        message = str(error)
        return jsonify({"error": {"code": code, "message": message}}), 400


@app.post("/api/effect")
def effect():
    session_name = request.json.get("session", "") if request.is_json else ""
    intensity = float(request.form.get("intensity", request.json.get("intensity", 55)) if request.is_json else request.form.get("intensity", "55"))
    session = RESULTS_ROOT / session_name
    restored_path = session / "restored.jpg"
    if not restored_path.exists():
        return jsonify({"error": {"code": "missing_session", "message": "Phiên không còn tồn tại."}}), 404
    restored = cv2.imread(str(restored_path))
    depth_path = session / "depth_map.jpg"
    depth_bgr = cv2.imread(str(depth_path))
    gray = cv2.cvtColor(depth_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    effected, soft_mask = apply_depth_effect(restored, gray, max(0.0, min(1.0, intensity / 100.0)))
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
        results, method = search_captions(query, top_k)
        return jsonify({"query": query, "method": method, "results": results})
    except StitchingError as error:
        return jsonify({"error": {"code": error.code, "message": str(error)}}), 400


@app.get("/api/result/<session_name>/<path:filename>")
def result_file(session_name: str, filename: str):
    session = RESULTS_ROOT / session_name
    if not session.exists():
        return jsonify({"error": {"code": "missing_session", "message": "Phiên không còn tồn tại."}}), 404
    return send_from_directory(session, filename)


@app.get("/api/export/<session_name>")
def export_session(session_name: str):
    session = RESULTS_ROOT / session_name
    if not session.exists():
        return jsonify({"error": {"code": "missing_session", "message": "Phiên không còn tồn tại."}}), 404
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zip_handle:
        for path in sorted(session.rglob("*")):
            if path.is_file():
                zip_handle.write(path, path.relative_to(session))
    archive.seek(0)
    return send_file(
        archive,
        mimetype="application/zip",
        as_attachment=True,
        download_name=f"pipeline_{session_name}.zip",
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
