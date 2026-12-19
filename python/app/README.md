# Media Studio Web App

Ứng dụng Flask nối các bước 1–4 của đồ án.

## Chạy

```powershell
python -m pip install -r python\requirements.txt pytest
python python\app\app.py
```

Mở `http://127.0.0.1:5000`.

## Mở ứng dụng bằng URL HTTPS công khai (Colab + Serveo)

Có thể chạy Flask trên Google Colab rồi tạo tunnel SSH qua Serveo.
**Người xem truy cập URL HTTPS được Serveo in ra, còn ứng dụng vẫn chạy trong phiên Colab.
Đây là URL tunnel tạm thời, không phải tên miền đã đăng ký riêng; giữ notebook và tunnel
chạy trong lúc demo.**

### Cell 1 — clone dự án và cài dependencies

```python
!git clone https://github.com/TUANNTLAP/document_CuoiKi_XuLyAnh.git
%cd /content/document_CuoiKi_XuLyAnh
!python -m pip install -r python/requirements.txt
```

### Cell 2 — chạy app nền và mở tunnel

```python
import os
import subprocess
import time

# Dùng Serveo cho tunnel này, không tạo thêm tunnel ngrok từ app.
os.environ.pop("NGROK_AUTHTOKEN", None)
app_process = subprocess.Popen(["python", "python/app/app.py"])
time.sleep(8)

# Thay tên bên dưới nếu Serveo báo tên đã được sử dụng.
!ssh -o StrictHostKeyChecking=no -R media-restoration-semantic-studio-203:80:localhost:5000 serveo.net
```

Mở URL HTTPS được hiện trong output, ví dụ
`https://media-restoration-semantic-studio-203.serveousercontent.com`.
Đừng đóng cell tunnel hoặc dừng runtime Colab khi đang demo. Nếu app chưa sẵn sàng sau
8 giây, đợi thêm rồi mở tunnel lại; nếu cell bị ngắt, chạy lại cell tunnel sau khi xác
nhận app vẫn chạy.

URL công khai cho phép người có đường dẫn truy cập ứng dụng. Chỉ chia sẻ khi cần demo và
dừng app/runtime sau đó. Không dùng tunnel này để đưa dữ liệu nhạy cảm lên mạng.

## API

- `POST /api/pipeline`: upload 1–3 ảnh, tham số `reference`, `intensity`, tùy chọn `clean`.
- Giao diện gửi `async=1&job=<mã>` để nhận HTTP `202` ngay rồi theo dõi tại
  `GET /api/progress/<mã>`; cách này tránh proxy Serveo/ngrok trả `502` cho pipeline chạy 2–3 phút.
- `POST /api/effect`: thay cường độ hiệu ứng bằng `session` và `intensity`.
- `POST /api/search`: tìm bộ sưu tập bằng `query`, `top_k`.
- `GET /api/export/<session>`: tải ZIP kết quả.

## Cấu trúc

`app.py` chỉ chứa route và phần đọc/ghi file; thuật toán nằm trong `python/pipeline/`
(xem mục **Quy định làm việc chung** trong `README.md` ở thư mục gốc).

| Bước | Module | Hiện tại |
|---|---|---|
| 1 | `pipeline/stitching.py` | SIFT + ratio test + RANSAC homography |
| 2 | `pipeline/restoration.py` | Baseline Gaussian + median; phương pháp nhóm: DRUNet (`RESTORATION_BACKEND=nlm` để chạy offline) |
| 3 | `pipeline/depth.py` | Depth Anything V2 Small + vùng chọn mềm (`DEPTH_BACKEND=pseudo` để chạy offline) |
| 4 | `pipeline/retrieval.py` | So khớp caption EN + VI (bản tạm, chờ OpenCLIP) |

Mỗi phiên lưu trong `results/<mã phiên>/`; depth thô lưu ở `depth_raw.png` (16 bit) để
`/api/effect` đổi cường độ hiệu ứng mà không phải ước lượng lại.
