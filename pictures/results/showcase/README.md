# Kết quả minh hoạ từng bước (mã 38)

Sinh bởi `python python\scripts\make_showcase.py`: chạy đúng các hàm của pipeline (bước 1–3) trên ba bộ ảnh mẫu.
Bước 4 (tìm kiếm) xem `pictures/results/retrieval/report.md` và `pictures/results/screenshots/`.
Ảnh đầu vào lấy từ `pictures/input/` (nguồn và giấy phép: mục "Nguồn ảnh" của `pictures/input/README.md`).

| Bộ | Đầu vào | Bước 1 | Phục hồi (PSNR ảnh hỏng → baseline → DRUNet) | Thời gian ghép / phục hồi / độ sâu |
|---|---|---|---|---|
| [coffee](coffee/overview.jpg) – Ảnh đơn coffee (có ảnh sạch) | 1 ảnh | accepted | 23.59 → 26.38 → 31.21 dB | 0.0 s / 13.2 s / 4.6 s |
| [S03](S03/overview.jpg) – Bộ 2 ảnh S03 cầu đá cổ | 2 ảnh | accepted | không có ảnh sạch cùng khung | 0.7 s / 21.5 s / 3.0 s |
| [S02](S02/overview.jpg) – Bộ 3 ảnh S02 sông thành phố | 3 ảnh | accepted | không có ảnh sạch cùng khung | 1.0 s / 57.7 s / 3.4 s |

Mỗi thư mục chứa: `01_input_*` (đầu vào), `02_*` (bước 1), `03_*` (bước 2: baseline, enhanced, crop phóng to, ảnh sai khác),
`04_*` (bước 3: depth map, vùng chọn mềm, biên, hiệu ứng cường độ 0,3 / 0,6 / 1,0), `overview.jpg` và `summary.json`.
Chạy trên CPU; thời gian chỉ mang tính tham khảo.
