# Ảnh đầu vào – Đồ án cuối kỳ (Intelligent Media Restoration & Semantic Archiving Studio)

Thư mục này được sinh bởi `python/scripts/prepare_inputs.py` (chạy lại từ thư mục gốc: `python python/scripts/prepare_inputs.py`, cần numpy, opencv-python và mạng).
Mọi phép làm hỏng ảnh dùng seed cố định (2026) nên chạy lại cho kết quả giống hệt. Ảnh được thu nhỏ về cạnh dài tối đa 1024 px.
Xem nhanh: `_preview.jpg`. Chi tiết từng file (nguồn, tham số hỏng ảnh): `manifest.json`.

## Cấu trúc

```
input/
├── scenes/                  # Bộ 2–3 ảnh cùng cảnh có vùng chồng lấp (bước 1 → 4)
│   └── Sxx_<ten>/
│       ├── clean/           # ảnh sạch (dùng làm ảnh tham chiếu sạch khi tính sai khác/PSNR/SSIM)
│       ├── noise/           # nhiễu
│       ├── blur/            # nhòe
│       ├── jpeg/            # nén JPEG
│       └── uneven_light/    # chiếu sáng không đều / thiếu sáng
├── single/                  # Ảnh đơn (bỏ qua bước 1), cùng 5 thư mục con như trên
├── error_cases/             # Tình huống lỗi cho mục 4 của đề
├── collection/              # Bộ sưu tập để lập chỉ mục tìm kiếm + captions.csv
├── queries.csv              # Câu truy vấn mẫu và cảnh mong đợi
├── manifest.json
└── _preview.jpg
```

**view1 luôn là ảnh tham chiếu** (ảnh ở giữa với bộ 3 ảnh), view2/view3 đều chồng lấp với view1.

**Chỉ dùng ảnh màu (3 kênh).** Ảnh nguồn xám hoặc gần như xám (dưới 15% số pixel có màu) bị loại khỏi
`scenes/`, `single/`, `collection/`; script tự kiểm tra điều này mỗi lần chạy. Ảnh xám chỉ còn ở `error_cases/E08_anh_xam/`
để thử thông báo lỗi.

## Các cảnh

| Cảnh | Số ảnh | Loại | Mô tả |
|---|---|---|---|
| S01_nha_tho_toi | 2 | ảnh thật | Nội thất nhà thờ, ánh sáng yếu, 2 ảnh xoay ngang |
| S02_song_thanh_pho | 3 | ảnh thật | Bờ sông với dãy cung điện dài, mặt nước phản chiếu có băng trôi, 3 ảnh lia ngang |
| S03_cau_da_co | 2 | ảnh thật | Cầu đá cổ nhiều vòm, 2 ảnh |
| S04_thuyen_buom_ground_truth | 3 | tổng hợp (biết homography) | 3 khung nhìn phối cảnh cắt từ 1 ảnh thuyền buồm bên pháo đài độ phân giải cao, có xoay ±4° và méo phối cảnh; homography chuẩn trong homography_ground_truth.json |

Đã thử nhanh SIFT + ratio test 0.75 + RANSAC: mọi cặp view_i → view1 đều ghép được ở cả 5 phiên bản
(nhòe là khó nhất, số inlier giảm mạnh). S04 có homography chuẩn trong `homography_ground_truth.json`
để đo sai số căn chỉnh (pixel) của nhóm.

## Kiểu hỏng ảnh (nhóm chọn **một** kiểu chính cho bước 2)

| Thư mục | Cách tạo |
|---|---|
| noise | Nhiễu Gauss cộng, sigma = 25 (thang 0–255) |
| blur | Nhòe chuyển động, kernel dài 15 px, góc ngẫu nhiên theo seed + nhiễu nhẹ sigma = 2 |
| jpeg | Nén JPEG chất lượng 10 (lưu trực tiếp, không nén lại) |
| uneven_light | Chiếu sáng không đều: nhân với trường sáng mượt (gradient + vignette, hệ số 0.08–1.0), gamma 1.2, nhiễu sigma = 4 |

Gợi ý so sánh với ảnh sạch sau khi ghép: dùng phép biến đổi ước lượng được trên ảnh hỏng để warp các ảnh trong `clean/`
theo cùng cách → có ảnh ghép sạch tương ứng để tính ảnh sai khác, PSNR, SSIM.

## Tình huống lỗi (`error_cases/`)

| Thư mục | Mục đích | Ứng dụng nên |
|---|---|---|
| E01_khac_canh | 2 ảnh màu khác cảnh (nhà thờ + cầu đá) | rejected, lý do ít inlier; đề nghị chỉ xử lý ảnh tham chiếu |
| E02_chong_lap_it | 2 khung nhìn cùng cảnh, chồng lấp chỉ ~4% | rejected hoặc cảnh báo vì vùng chồng lấp quá nhỏ (số inlier có thể vẫn đủ → cần thêm tiêu chí diện tích chồng lấp) |
| E03_qua_3_anh | 4 ảnh | báo lỗi: chỉ nhận 1–3 ảnh |
| E04_file_khong_phai_anh | file văn bản đổi đuôi .jpg, file .txt | báo lỗi định dạng |
| E05_anh_bi_hong | JPEG bị cắt cụt | báo lỗi không đọc được ảnh |
| E06_anh_qua_nho | ảnh 24×24 | báo ảnh quá nhỏ / không đủ đặc trưng |
| E07_hai_anh_giong_het | 2 ảnh trùng nhau | accepted (biến đổi đơn vị) hoặc cảnh báo ảnh trùng |
| E08_anh_xam | ảnh xám 1 kênh (PNG) và ảnh xám lưu JPEG 3 kênh | báo lỗi: ứng dụng chỉ nhận ảnh màu |

Truy vấn trống / chỉ khoảng trắng / ngôn ngữ không hỗ trợ: xem các dòng `Q_ERR_*`, `Q_lang_*` trong `queries.csv`.

## Bộ sưu tập (`collection/`)

20 ảnh đủ loại chủ đề làm ảnh gây nhiễu; mô tả tiếng Anh/Việt trong `captions.csv`.
Khi chạy pipeline, thêm ảnh đã phục hồi (và ảnh hiệu ứng) của các cảnh S01–S04 vào bộ sưu tập rồi thử các câu trong `queries.csv`:
cảnh mong đợi nên nằm trong top-K.

## Nguồn ảnh

Ảnh **không do nhóm tự chụp**; được tải từ các repo công khai dưới đây và chỉ dùng cho mục đích học tập.
Đường dẫn gốc của từng ảnh nằm trong trường `original` của `manifest.json`.

- **OpenCV opencv_extra – testdata/stitching (bộ ảnh kiểm thử ghép ảnh)** – https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/stitching/
- **OpenCV – samples/data** – https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/
- **scikit-image v0.21.0 – skimage/data (xem skimage/data/README.txt về giấy phép)** – https://raw.githubusercontent.com/scikit-image/scikit-image/v0.21.0/skimage/data/

Đề cho phép dùng ảnh tự chụp hoặc ảnh được phép sử dụng; nếu nộp kèm bộ ảnh này, ghi rõ nguồn như trên
(hoặc chỉ nộp script `python/scripts/prepare_inputs.py` như "cách lấy ảnh"). Nên bổ sung 1–2 bộ ảnh tự chụp bằng điện thoại
(2–3 ảnh lia ngang cùng cảnh, chồng lấp ~40–60%) và đặt theo cùng cấu trúc `scenes/Sxx_<ten>/clean/viewN.jpg`.
