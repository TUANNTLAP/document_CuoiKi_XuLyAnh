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

## Implementation

- Bước 1 dùng trực tiếp `python/pipeline/stitching.py`.
- Bước 2 baseline là Gaussian + median, phương pháp thứ hai là fast non-local means.
- Bước 3 dùng pseudo-depth fallback chạy offline. MiDaS/Depth Anything là tùy chọn và không có weights trong repo.
- Bước 4 hỗ trợ tìm kiếm English + Tiếng Việt theo caption fallback. Có thể thay bằng CLIP/OpenCLIP cùng model image/text encoder; hiện chưa cài model nặng để tránh làm thay đổi môi trường.
