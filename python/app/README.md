# Media Studio Web App

Ứng dụng Flask nối các bước 1–4 của đồ án.

## Chạy

```powershell
python -m pip install -r python\requirements.txt pytest
python python\app\app.py
```

Mở `http://127.0.0.1:5000`.

## API

- `POST /api/pipeline`: upload 1–3 ảnh, tham số `reference`, `intensity`, tùy chọn `clean`.
- `POST /api/effect`: thay cường độ hiệu ứng bằng `session` và `intensity`.
- `POST /api/search`: tìm bộ sưu tập bằng `query`, `top_k`.
- `GET /api/export/<session>`: tải ZIP kết quả.

## Cấu trúc

`app.py` chỉ chứa route và phần đọc/ghi file; thuật toán nằm trong `python/pipeline/`
(xem mục **Quy định làm việc chung** trong `README.md` ở thư mục gốc).

| Bước | Module | Hiện tại |
|---|---|---|
| 1 | `pipeline/stitching.py` | SIFT + ratio test + RANSAC homography |
| 2 | `pipeline/restoration.py` | Baseline Gaussian + median; phương pháp nhóm: Fast Non-local Means (bản tạm) |
| 3 | `pipeline/depth.py` | Pseudo-depth chạy offline (bản tạm, chờ MiDaS/Depth Anything) |
| 4 | `pipeline/retrieval.py` | So khớp caption EN + VI (bản tạm, chờ OpenCLIP) |

Mỗi phiên lưu trong `results/<mã phiên>/`; depth thô lưu ở `depth_raw.png` (16 bit) để
`/api/effect` đổi cường độ hiệu ứng mà không phải ước lượng lại.
