# Căn chỉnh và hợp nhất ảnh (TV1)

`stitching.py` thực hiện bước 1 trong pipeline: kiểm tra 1–3 ảnh màu, căn chỉnh
các ảnh cùng cảnh theo ảnh tham chiếu, hợp nhất panorama, và trả trạng thái
`accepted`/`rejected` cùng lý do. Ảnh đơn được chấp nhận và bỏ qua căn chỉnh;
nếu ghép thất bại, ảnh tham chiếu vẫn được giữ làm đầu vào dự phòng cho bước sau.

## Phương pháp

- Dùng SIFT + BFMatcher (L2), lọc Lowe ratio test với ngưỡng 0.75.
- Ước lượng homography từ ảnh nguồn về ảnh tham chiếu bằng RANSAC (ngưỡng
  reprojection 4 px). SIFT được chọn vì README của bộ dữ liệu ghi nhận ghép được
  các cặp ảnh ở cả năm điều kiện đầu vào, kể cả ảnh nhòe.
- Từ chối ảnh đơn sắc (dưới 5% pixel có màu) nhưng cho phép ảnh tối/
  uneven-light bị giảm chroma; ảnh xám 1 kênh và JPEG grayscale vẫn bị từ chối.
- Chấp nhận cặp ảnh khi có ít nhất 12 inlier, tỷ lệ inlier từ 20%, vùng chồng
  lấp tối thiểu 10%, homography hợp lệ và khung ghép nằm trong giới hạn bộ nhớ.
- Warp ảnh và mask về một canvas chung; blend vùng chồng lấp bằng trọng số
  khoảng cách tới biên để giảm đường nối. Mask kết quả đánh dấu pixel có dữ liệu.

Homography giả định các ảnh có cảnh tương đối phẳng/chuyển động camera gần kiểu
projective. Parallax mạnh hoặc vật thể chuyển động có thể gây bóng/đường nối;
trường hợp này được giữ ở trạng thái `rejected` nếu kiểm tra hình học không đạt.

## Cài đặt và chạy

Từ thư mục gốc repository trên Windows:

```powershell
python -m pip install -r python\requirements.txt
python python\pipeline\stitching.py pictures\input\scenes\S01_nha_tho_toi\noise\view1.jpg pictures\input\scenes\S01_nha_tho_toi\noise\view2.jpg
```

Chọn ảnh tham chiếu bằng số thứ tự bắt đầu từ 1 và chọn thư mục lưu kết quả:

```powershell
python python\pipeline\stitching.py image1.jpg image2.jpg image3.jpg --reference 1 --output-dir results\stitching
```

Nếu ghép bị từ chối khi chạy trong terminal tương tác, chương trình sẽ cho chọn
ảnh tham chiếu khác và thử ghép lại. Nhấn Enter để giữ ảnh tham chiếu hiện tại.
Khi chạy không tương tác, dùng `--reference N` để chỉ định ảnh tham chiếu.

Ghép hàng loạt tất cả ảnh trong các thư mục `clean` từ S1 đến S4:

```powershell
python python\pipeline\stitching.py --all-clean
```

Mỗi cảnh được lưu riêng trong `pictures/results/stitching/S1/` đến
`pictures/results/stitching/S4/`. Có thể truyền `--output-dir` để đổi thư mục
kết quả gốc.

Mặc định kết quả nằm trong `pictures/results/stitching/`:

- `panorama.jpg`: ảnh ghép (hoặc ảnh tham chiếu nếu bị rejected).
- `warp_overlay.jpg`: ảnh chồng sau warp.
- `valid_mask.png`: vùng pixel có dữ liệu.
- `summary.json`: trạng thái, lý do, homography, số keypoint/match/inlier và
  tỷ lệ overlap; cấu trúc này dùng làm metadata cho các bước pipeline tiếp theo.
- `pair_*`: trực quan hóa match trước lọc, sau ratio test và các inlier RANSAC.

CLI trả mã thoát `0` khi accepted, `1` khi rejected (kết quả fallback vẫn được
lưu), và `2` khi đầu vào không hợp lệ hoặc không ghi được kết quả.

## Nối vào pipeline

```python
# chạy từ thư mục python/ (hoặc thêm python/ vào sys.path)
from pipeline.stitching import load_images, stitch_images

images, paths = load_images(uploaded_files)
step1 = stitch_images(images, reference_index=0)
if not step1.accepted:
    print(step1.message)  # báo lý do; ảnh tham chiếu là panorama fallback
image_for_restoration = step1.panorama
metadata = step1.to_dict()
valid_pixels = step1.valid_mask
```

`metadata` chứa trạng thái/lý do, homography, số match/inlier và overlap; các
ảnh trực quan hóa có sẵn trong `step1.pairs`. `paths` giữ đường dẫn tương ứng với
thứ tự tải lên để backend lưu phiên hoặc tạo bản ghép sạch bằng cùng homography.

## Kiểm thử

```powershell
python -m pip install pytest
python -m pytest python\tests\test_stitching.py
```

Các kiểm tra bao gồm homography chuẩn S04, mọi biến thể scene có sẵn, các trường
hợp khác cảnh/overlap thấp, ảnh đơn/trùng, ảnh xám/hỏng/quá nhỏ và tệp kết quả.

Chạy riêng các ca kiểm thử được giao cho TV1 (KT05, KT06, KT12) và lưu báo cáo
cùng ảnh chẩn đoán:

```powershell
python python\scripts\validate.py
```

Kết quả nằm trong `pictures/results/tv1_validation/`. Bảng truy vết công việc,
tiêu chí và ca kiểm thử TV1 nằm trong
[`README.md`](../../README.md).
