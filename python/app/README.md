# Media Studio Web App

Ứng dụng Flask nối các bước 1–4 của đồ án.

## Chạy

```powershell
python -m pip install -r python\requirements.txt pytest
python python\app\app.py
```

Mở `http://127.0.0.1:5000`.

## Mở ứng dụng bằng URL HTTPS công khai (Colab + ngrok)

Khi chạy trên Google Colab, có thể mở ứng dụng qua tên miền HTTPS do ngrok cấp mà
không cần chia sẻ địa chỉ IP. URL miễn phí thường là tên miền tạm (`*.ngrok-free.app`),
không phải tên miền riêng; phiên Colab và tiến trình ứng dụng phải tiếp tục chạy để URL hoạt động.

1. Tạo tài khoản ngrok và lấy **authtoken**. Trong Colab, lưu token trong **Secrets**
   với tên `NGROK_AUTHTOKEN` (bật quyền truy cập cho notebook); không ghi token vào mã nguồn.
2. Clone repository và cài dependencies:

   ```python
   from google.colab import userdata
   import os

   os.environ["NGROK_AUTHTOKEN"] = userdata.get("NGROK_AUTHTOKEN")
   !git clone https://github.com/TUANNTLAP/document_CuoiKi_XuLyAnh.git
   %cd /content/document_CuoiKi_XuLyAnh
   !python -m pip install -r python/requirements.txt
   ```

3. Khởi chạy web app:

   ```python
   !python python/app/app.py
   ```

   Mở URL `https://...ngrok-free.app` được in ra ở dòng **Truy cập ứng dụng**.
   Không đặt `NGROK_AUTHTOKEN` thì ứng dụng vẫn chạy local như trước tại
   `http://127.0.0.1:5000`. Nếu đặt `PORT`, app và tunnel cùng sử dụng cổng đó.

URL công khai cho phép người có đường dẫn gửi request đến ứng dụng; chỉ chia sẻ với người
được phép và dừng tiến trình/phiên Colab khi trình diễn xong. Không chia sẻ authtoken.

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
| 2 | `pipeline/restoration.py` | Baseline Gaussian + median; phương pháp nhóm: DRUNet (`RESTORATION_BACKEND=nlm` để chạy offline) |
| 3 | `pipeline/depth.py` | Depth Anything V2 Small + vùng chọn mềm (`DEPTH_BACKEND=pseudo` để chạy offline) |
| 4 | `pipeline/retrieval.py` | So khớp caption EN + VI (bản tạm, chờ OpenCLIP) |

Mỗi phiên lưu trong `results/<mã phiên>/`; depth thô lưu ở `depth_raw.png` (16 bit) để
`/api/effect` đổi cường độ hiệu ứng mà không phải ước lượng lại.
