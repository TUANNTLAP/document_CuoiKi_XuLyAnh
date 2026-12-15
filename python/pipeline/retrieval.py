"""Bước 4 – Tìm ảnh bằng câu mô tả (TV3).

Mô hình: OpenCLIP ``xlm-roberta-base-ViT-B-32`` (weights ``laion5b_s13b_b90k``), nạp nửa độ chính xác
(fp16). Bộ mã hoá ảnh (ViT-B/32) và bộ mã hoá văn bản (XLM-RoBERTa base) thuộc **cùng một mô hình**,
huấn luyện chung trên LAION-5B, nên vector ảnh và vector câu so sánh trực tiếp được (cosine).
Ngôn ngữ truy vấn hỗ trợ: tiếng Việt, tiếng Anh. Phương án 2: ViCLIP-OT (chỉ tiếng Việt).

API công khai (app.py chỉ gọi các tên dưới đây):
    METHOD_INFO: dict                       "method", "short", "supported_languages", "backend", ...
    list_collection() -> list[dict]         ảnh trong pictures/input/collection (captions.csv)
    search(query, top_k) -> list[dict]      [{"id", "file", "origin", "score", ...}] giảm dần theo score
    add_image(path, meta) -> dict           sao chép ảnh vào thư viện tìm kiếm và lập chỉ mục
    status() -> dict                        trạng thái chỉ mục (không nạp mô hình)
    refresh_index(force=False) -> int       mã hoá ảnh chưa có vector; force=True: mã hoá lại hết
    export_archive() -> bytes               ZIP: ảnh thư viện + library.json + vector
    import_archive(data) -> dict            nạp ZIP đã xuất, dựng lại chỉ mục
    library_file(name) -> Path              đường dẫn ảnh trong thư viện (để app gửi file)

Lỗi: PipelineError("empty_query" | "model_missing" | "invalid_archive", ...).

Cấu hình bằng biến môi trường:
    RETRIEVAL_BACKEND    openclip (mặc định) | viclip-ot | debug-caption (chỉ để test, KHÔNG dùng để nộp)
    RETRIEVAL_PRECISION  fp16 (mặc định) | fp32
    RETRIEVAL_DATA_DIR   nơi lưu thư viện + chỉ mục (mặc định python/search_data/)

Dữ liệu lưu trên đĩa (tự nạp lại khi khởi động lại app):
    <data>/library/images/*.jpg      ảnh đã phục hồi (và ảnh hiệu ứng nếu chọn) do pipeline thêm vào
    <data>/library/library.json      metadata của các ảnh trên
    <data>/index/<backend>/          embeddings.npy + ids.json + info.json
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shutil
import threading
import time
import unicodedata
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath

import numpy as np

from .errors import PipelineError
from .paths import CAPTIONS_CSV, COLLECTION_DIR, MODELS_DIR, SEARCH_DATA_DIR

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ======================================================================== bộ mã hoá (encoder)
class Encoder:
    """Giao diện chung: trả vector float32 đã chuẩn hoá L2, mỗi hàng một ảnh/câu."""

    key = "base"
    name = ""
    languages: list[str] = []

    def encode_images(self, paths: list[Path]) -> np.ndarray:
        raise NotImplementedError

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def info(self) -> dict[str, object]:
        return {"backend": self.key, "model": self.name, "supported_languages": self.languages}


def _model_missing(detail: str) -> PipelineError:
    return PipelineError(
        "model_missing",
        "Chưa dùng được mô hình tìm kiếm ảnh–văn bản. "
        "Cài thư viện: python -m pip install -r python/requirements.txt; lần chạy đầu cần mạng "
        f"để tải weights vào python/models/. Chi tiết: {detail}",
    )


class _TorchEncoder(Encoder):
    """Phần dùng chung cho các encoder PyTorch: chọn thiết bị, fp16 và tự lùi về fp32 trên CPU."""

    batch_size = 16

    def __init__(self, precision: str = "fp16") -> None:
        self.precision = precision
        self.effective_precision = precision
        self.device = None
        self.model = None
        self.load_seconds: float | None = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self.model is not None:
            return
        with self._lock:
            if self.model is not None:
                return
            # Mọi file tải về (weights, tokenizer, config) nằm trong python/models/ (đã bỏ qua trong git).
            os.environ.setdefault("HF_HOME", str(MODELS_DIR / "huggingface"))
            try:
                import torch  # noqa: F401
            except ImportError as error:
                raise _model_missing(f"thiếu thư viện ({error.name})") from error
            start = time.perf_counter()
            self._load()
            self.load_seconds = round(time.perf_counter() - start, 2)

    def _load(self) -> None:
        raise NotImplementedError

    def _run(self, fn):
        """Chạy suy luận; nếu CPU không hỗ trợ phép tính fp16 thì chuyển mô hình sang fp32 và chạy lại."""
        import torch

        with torch.no_grad():
            try:
                return fn()
            except RuntimeError as error:
                if self.effective_precision != "fp16" or "Half" not in str(error):
                    raise
                self.model.float()
                self.effective_precision = "fp32 (CPU không hỗ trợ phép tính fp16)"
                return fn()

    def info(self) -> dict[str, object]:
        data = super().info()
        data.update({"precision": self.effective_precision, "device": str(self.device) if self.device else None,
                     "loaded": self.model is not None, "load_seconds": self.load_seconds})
        return data


class OpenClipEncoder(_TorchEncoder):
    key = "openclip"
    model_name = "xlm-roberta-base-ViT-B-32"
    pretrained = "laion5b_s13b_b90k"
    name = f"OpenCLIP {model_name} ({pretrained})"
    languages = ["Tiếng Việt", "English"]

    def _load(self) -> None:
        try:
            import open_clip
            import torch
            import transformers  # noqa: F401  (bộ mã hoá văn bản XLM-RoBERTa)
        except ImportError as error:
            raise _model_missing(f"thiếu thư viện ({error.name})") from error
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name, pretrained=self.pretrained, precision=self.precision,
                device=self.device, cache_dir=str(MODELS_DIR / "open_clip"),
            )
            tokenizer = open_clip.get_tokenizer(self.model_name)
        except Exception as error:  # mạng, thiếu file, hết bộ nhớ...
            raise _model_missing(f"{type(error).__name__}: {error}") from error
        model.eval()
        self.preprocess, self.tokenizer, self.model = preprocess, tokenizer, model

    def _dtype(self):
        return next(self.model.visual.parameters()).dtype

    def encode_images(self, paths: list[Path]) -> np.ndarray:
        self._ensure_loaded()
        import torch
        from PIL import Image

        chunks = []
        for start in range(0, len(paths), self.batch_size):
            batch = []
            for path in paths[start:start + self.batch_size]:
                with Image.open(path) as image:
                    batch.append(self.preprocess(image.convert("RGB")))
            pixels = torch.stack(batch).to(self.device)
            chunks.append(self._run(lambda: self.model.encode_image(
                pixels.to(dtype=self._dtype()), normalize=True).float().cpu().numpy()))
        return np.concatenate(chunks).astype(np.float32)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        self._ensure_loaded()
        tokens = self.tokenizer(texts).to(self.device)
        return self._run(lambda: self.model.encode_text(tokens, normalize=True).float().cpu().numpy()).astype(np.float32)


class ViClipOtEncoder(_TorchEncoder):
    """Phương án 2: ViCLIP-OT (Đại học Cần Thơ) – chỉ tiếng Việt, giấy phép GPL-3.0.

    Cần transformers>=4.57, torch>=2.8, torchvision, timm (xem python/requirements.txt).
    """

    key = "viclip-ot"
    repo = "minhnguyent546/ViCLIP-OT"
    name = f"ViCLIP-OT ({repo})"
    languages = ["Tiếng Việt"]

    def _load(self) -> None:
        try:
            import torch
            from transformers import AutoModel
        except ImportError as error:
            raise _model_missing(f"thiếu thư viện ({error.name})") from error
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            model = AutoModel.from_pretrained(self.repo, trust_remote_code=True)
        except Exception as error:
            raise _model_missing(f"{type(error).__name__}: {error}") from error
        if self.precision == "fp16":
            model = model.half()
        self.model = model.to(self.device).eval()

    def encode_images(self, paths: list[Path]) -> np.ndarray:
        self._ensure_loaded()
        from PIL import Image

        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        out = self._run(lambda: self.model.encode_image(
            images=images, batch_size=self.batch_size, show_progress_bar=False,
            convert_to_tensor=True, normalize=True))
        return out.float().cpu().numpy().astype(np.float32)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        self._ensure_loaded()
        out = self._run(lambda: self.model.encode_text(
            sentences=texts, batch_size=self.batch_size, show_progress_bar=False,
            convert_to_tensor=True, normalize=True, padding=True, truncation=True, max_length=128))
        return out.float().cpu().numpy().astype(np.float32)


def _strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower()).replace("đ", "d")
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


class DebugCaptionEncoder(Encoder):
    """CHỈ ĐỂ TEST/PHÁT TRIỂN khi chưa có mô hình: "ảnh" được mã hoá từ caption trong captions.csv
    hoặc meta["caption"]. Không phải mô hình ảnh–văn bản, không dùng để nộp."""

    key = "debug-caption"
    name = "Debug caption hashing (không phải mô hình ảnh–văn bản)"
    languages = ["Tiếng Việt", "English"]
    dim = 4096

    def __init__(self) -> None:
        self.captions: dict[str, str] = {}
        self.image_calls = 0

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, np.float32)
        for token in re.findall(r"\w{2,}", _strip_accents(text)):
            vector[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else vector

    def encode_images(self, paths: list[Path]) -> np.ndarray:
        self.image_calls += len(paths)
        return np.stack([self._vector(self.captions.get(Path(p).name, "")) for p in paths])

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vector(t) for t in texts])


ENCODERS = {"openclip": OpenClipEncoder, "viclip-ot": ViClipOtEncoder, "debug-caption": DebugCaptionEncoder}


def make_encoder(backend: str, precision: str = "fp16") -> Encoder:
    if backend not in ENCODERS:
        raise PipelineError("invalid_backend", f"RETRIEVAL_BACKEND không hợp lệ: {backend} (chọn: {', '.join(ENCODERS)})")
    cls = ENCODERS[backend]
    return cls(precision) if issubclass(cls, _TorchEncoder) else cls()


# ======================================================================== chỉ mục
def list_collection() -> list[dict[str, str]]:
    if not CAPTIONS_CSV.exists():
        return []
    with CAPTIONS_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


class ImageIndex:
    """Chỉ mục vector của: ảnh trong pictures/input/collection + ảnh pipeline thêm vào thư viện."""

    def __init__(self, encoder: Encoder, data_dir: Path, include_collection: bool = True) -> None:
        self.encoder = encoder
        self.data_dir = Path(data_dir)
        self.library_dir = self.data_dir / "library"
        self.images_dir = self.library_dir / "images"
        self.library_json = self.library_dir / "library.json"
        self.index_dir = self.data_dir / "index" / encoder.key
        self.include_collection = include_collection
        self.vectors: dict[str, np.ndarray] = {}
        self.last_encode_seconds: float | None = None
        self._lock = threading.RLock()
        self._load_vectors()

    # ---------------------------------------------------------------- danh sách ảnh
    def _library_entries(self) -> list[dict[str, object]]:
        if not self.library_json.exists():
            return []
        return json.loads(self.library_json.read_text(encoding="utf-8"))

    def _write_library(self, entries: list[dict[str, object]]) -> None:
        self.library_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.library_json.with_suffix(".tmp")
        tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.library_json)

    def entries(self) -> list[dict[str, object]]:
        items: list[dict[str, object]] = []
        if self.include_collection:
            for row in list_collection():
                path = COLLECTION_DIR / row["file"]
                if path.exists():
                    items.append({"id": f"collection/{row['file']}", "file": row["file"], "origin": "collection",
                                  "path": path, "caption_en": row.get("caption_en", ""),
                                  "caption_vi": row.get("caption_vi", ""), "kind": "collection"})
        for entry in self._library_entries():
            path = self.images_dir / str(entry["file"])
            if path.exists():
                items.append({**entry, "id": f"library/{entry['file']}", "origin": "library", "path": path})
        if isinstance(self.encoder, DebugCaptionEncoder):
            for item in items:
                self.encoder.captions[Path(item["path"]).name] = " ".join(
                    str(item.get(k, "")) for k in ("caption_en", "caption_vi", "caption"))
        return items

    # ---------------------------------------------------------------- lưu / nạp vector
    def _load_vectors(self) -> None:
        info_path = self.index_dir / "info.json"
        if not info_path.exists():
            return
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info.get("backend") != self.encoder.key or info.get("model") != self.encoder.name:
            return  # chỉ mục của mô hình khác -> bỏ, mã hoá lại
        ids = json.loads((self.index_dir / "ids.json").read_text(encoding="utf-8"))
        matrix = np.load(self.index_dir / "embeddings.npy")
        self.vectors = {i: matrix[n] for n, i in enumerate(ids)}

    def save(self) -> None:
        with self._lock:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            ids = sorted(self.vectors)
            matrix = np.stack([self.vectors[i] for i in ids]) if ids else np.zeros((0, 1), np.float32)
            np.save(self.index_dir / "embeddings.npy", matrix.astype(np.float32))
            (self.index_dir / "ids.json").write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")
            info = {"backend": self.encoder.key, "model": self.encoder.name, "count": len(ids),
                    "dim": int(matrix.shape[1]) if ids else None, "updated": datetime.now().isoformat(timespec="seconds")}
            (self.index_dir / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    def refresh(self, force: bool = False) -> int:
        """Mã hoá các ảnh chưa có vector (force: tất cả). Trả về số ảnh vừa mã hoá."""
        with self._lock:
            items = self.entries()
            valid = {str(i["id"]) for i in items}
            if force:
                self.vectors = {}
            stale = set(self.vectors) - valid
            for key in stale:
                del self.vectors[key]
            missing = [i for i in items if i["id"] not in self.vectors]
            if missing:
                start = time.perf_counter()
                matrix = self.encoder.encode_images([Path(i["path"]) for i in missing])
                self.last_encode_seconds = round(time.perf_counter() - start, 2)
                for item, vector in zip(missing, matrix):
                    self.vectors[str(item["id"])] = vector.astype(np.float32)
            if missing or stale:
                self.save()
            return len(missing)

    # ---------------------------------------------------------------- thao tác
    def add_image(self, source: Path, meta: dict[str, object] | None = None) -> dict[str, object]:
        """Sao chép ảnh vào thư viện, ghi metadata rồi mã hoá. Nếu chưa có mô hình, ảnh vẫn được lưu
        và sẽ tự được mã hoá ở lần tìm kiếm/refresh tiếp theo (trường "indexed" = False)."""
        source = Path(source)
        if source.suffix.lower() not in IMAGE_SUFFIXES or not source.exists():
            raise PipelineError("invalid_file", f"Không thêm được ảnh vào chỉ mục: {source.name}")
        meta = dict(meta or {})
        with self._lock:
            self.images_dir.mkdir(parents=True, exist_ok=True)
            stem = re.sub(r"[^\w-]+", "_", str(meta.get("name") or source.stem))[:60]
            name = f"{datetime.now():%Y%m%d_%H%M%S}_{stem}_{hashlib.md5(source.read_bytes()).hexdigest()[:6]}{source.suffix.lower()}"
            shutil.copy2(source, self.images_dir / name)
            entry = {"file": name, "kind": meta.pop("kind", "restored"),
                     "added": datetime.now().isoformat(timespec="seconds"), **meta}
            entries = self._library_entries()
            entries.append(entry)
            self._write_library(entries)
            try:
                self.refresh()
                indexed = True
            except PipelineError:
                indexed = False
            return {**entry, "id": f"library/{name}", "indexed": indexed}

    def search(self, query: str, top_k: int = 5) -> list[dict[str, object]]:
        if not query or not query.strip():
            raise PipelineError("empty_query", "Câu mô tả không được để trống.")
        top_k = max(1, int(top_k))
        with self._lock:
            self.refresh()
            items = {str(i["id"]): i for i in self.entries()}
            ids = [i for i in self.vectors if i in items]
            if not ids:
                return []
            matrix = np.stack([self.vectors[i] for i in ids])
        query_vector = self.encoder.encode_texts([query.strip()])[0]
        scores = matrix @ query_vector
        order = np.argsort(-scores)[:top_k]
        results = []
        for n in order:
            item = {k: v for k, v in items[ids[n]].items() if k != "path"}
            item["score"] = round(float(scores[n]), 4)
            results.append(item)
        return results

    def stats(self) -> dict[str, object]:
        items = self.entries()
        return {"images": len(items), "indexed": sum(1 for i in items if i["id"] in self.vectors),
                "library_images": sum(1 for i in items if i["origin"] == "library"),
                "data_dir": str(self.data_dir), "last_encode_seconds": self.last_encode_seconds}

    # ---------------------------------------------------------------- xuất / nhập
    def export_archive(self) -> bytes:
        with self._lock:
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("manifest.json", json.dumps({
                    "type": "media-studio-search-collection", "version": 1,
                    "backend": self.encoder.key, "model": self.encoder.name,
                    "exported": datetime.now().isoformat(timespec="seconds"),
                    "note": "Ảnh trong pictures/input/collection có sẵn trong repo nên không đóng gói lại.",
                }, ensure_ascii=False, indent=2))
                if self.library_json.exists():
                    archive.write(self.library_json, "library/library.json")
                for path in sorted(self.images_dir.glob("*")) if self.images_dir.exists() else []:
                    archive.write(path, f"library/images/{path.name}")
                for name in ("embeddings.npy", "ids.json", "info.json"):
                    path = self.index_dir / name
                    if path.exists():
                        archive.write(path, f"index/{self.encoder.key}/{name}")
            return buffer.getvalue()

    def import_archive(self, data: bytes) -> dict[str, object]:
        try:
            archive = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile as error:
            raise PipelineError("invalid_archive", "File tải lên không phải ZIP bộ sưu tập hợp lệ.") from error
        with archive, self._lock:
            names = archive.namelist()
            if "manifest.json" not in names or "library/library.json" not in names:
                raise PipelineError("invalid_archive", "ZIP thiếu manifest.json hoặc library/library.json.")
            incoming = json.loads(archive.read("library/library.json").decode("utf-8"))
            current = self._library_entries()
            known = {str(e["file"]) for e in current}
            self.images_dir.mkdir(parents=True, exist_ok=True)
            added = 0
            for entry in incoming:
                name = PurePosixPath(str(entry.get("file", ""))).name
                member = f"library/images/{name}"
                if not name or name in known or member not in names or Path(name).suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                (self.images_dir / name).write_bytes(archive.read(member))
                current.append({**entry, "file": name})
                known.add(name)
                added += 1
            self._write_library(current)
            # Dùng lại vector trong ZIP nếu cùng mô hình -> không phải mã hoá lại.
            prefix = f"index/{self.encoder.key}/"
            if all(prefix + n in names for n in ("embeddings.npy", "ids.json", "info.json")):
                info = json.loads(archive.read(prefix + "info.json").decode("utf-8"))
                if info.get("model") == self.encoder.name:
                    ids = json.loads(archive.read(prefix + "ids.json").decode("utf-8"))
                    matrix = np.load(io.BytesIO(archive.read(prefix + "embeddings.npy")))
                    for n, key in enumerate(ids):
                        self.vectors.setdefault(str(key), matrix[n].astype(np.float32))
        try:
            encoded = self.refresh()
        except PipelineError:
            encoded = None
        return {"added_images": added, "encoded": encoded, **self.stats()}


# ======================================================================== API mức module
METHOD_INFO: dict[str, object] = {}
_index: ImageIndex | None = None
_module_lock = threading.Lock()


def configure(backend: str | None = None, precision: str | None = None,
              data_dir: Path | None = None, encoder: Encoder | None = None) -> None:
    """Chọn backend / thư mục dữ liệu. Gọi lại sẽ tạo chỉ mục mới (dùng trong test và script)."""
    global _index
    backend = backend or os.environ.get("RETRIEVAL_BACKEND", "openclip")
    precision = precision or os.environ.get("RETRIEVAL_PRECISION", "fp16")
    data_dir = Path(data_dir or os.environ.get("RETRIEVAL_DATA_DIR") or SEARCH_DATA_DIR)
    encoder = encoder or make_encoder(backend, precision)
    with _module_lock:
        _index = ImageIndex(encoder, data_dir)
    short = {"openclip": "OpenCLIP xlm-roberta-base-ViT-B-32", "viclip-ot": "ViCLIP-OT",
             "debug-caption": "debug caption (chỉ để test)"}.get(encoder.key, encoder.key)
    METHOD_INFO.clear()
    METHOD_INFO.update({
        "method": f"{encoder.name}" + (f", {precision}" if isinstance(encoder, _TorchEncoder) else ""),
        "short": short,
        "backend": encoder.key,
        "supported_languages": list(encoder.languages),
        "index_source": "ảnh đã phục hồi (mặc định) + bộ sưu tập pictures/input/collection",
        "similarity": "cosine giữa vector ảnh và vector câu mô tả (cùng một mô hình)",
    })


def get_index() -> ImageIndex:
    if _index is None:
        configure()
    return _index  # type: ignore[return-value]


def search(query: str, top_k: int = 5) -> list[dict[str, object]]:
    return get_index().search(query, top_k)


def add_image(path: Path, meta: dict[str, object] | None = None) -> dict[str, object]:
    return get_index().add_image(Path(path), meta)


def refresh_index(force: bool = False) -> int:
    return get_index().refresh(force=force)


def status() -> dict[str, object]:
    index = get_index()
    return {**index.encoder.info(), **index.stats()}


def export_archive() -> bytes:
    return get_index().export_archive()


def import_archive(data: bytes) -> dict[str, object]:
    return get_index().import_archive(data)


def library_file(name: str) -> Path:
    safe = PurePosixPath(name).name
    path = get_index().images_dir / safe
    if not safe or not path.exists():
        raise PipelineError("missing_file", f"Không có ảnh {safe} trong thư viện tìm kiếm.")
    return path


configure()
