# Final Project — README và trạng thái theo phân công

README này là điểm bắt đầu cho cả nhóm: cách chạy, cấu trúc thư mục, quy định làm việc chung,
rồi trạng thái từng phần theo phân công. Ứng dụng web đã chạy đủ 4 bước (ghép → phục hồi →
chiều sâu → tìm kiếm). Bước 2 (DRUNet) và bước 3 (Depth Anything V2 Small) đã được TV2 thay bản tạm.

## Bắt đầu nhanh (đọc trước)

Cần: Python 3.10 trở lên, Git, khoảng 3 GB ổ trống và mạng ở **lần chạy đầu tiên**.
Mọi lệnh chạy từ **thư mục gốc** repository (PowerShell).

```powershell
# 1. Lấy code mới nhất
git pull

# 2. Cài thư viện (lần đầu, hoặc khi requirements.txt thay đổi)
python -m pip install -r python\requirements.txt

# 3. Chạy ứng dụng web, rồi mở http://127.0.0.1:5000
python python\app\app.py
```

**Mô hình tìm kiếm (bước 4) không có trên GitHub** – file weights 1,46 GB, vượt giới hạn 100 MB
của GitHub. Lần đầu bấm "Tìm kiếm" (hoặc chạy `eval_retrieval.py`), máy **tự tải** mô hình
OpenCLIP từ Hugging Face vào `python/models/` (vài phút). Từ lần sau chạy không cần mạng.

- Mạng chậm / không vào được Hugging Face: xin bạn cùng nhóm chép nguyên thư mục `python/models/`
  (~1,4 GB, qua USB/Drive) vào đúng chỗ đó trên máy mình, rồi chạy với `$env:HF_HUB_OFFLINE="1"`.
- Chưa có mô hình: bước 1–3 vẫn chạy bình thường, chỉ ô tìm kiếm báo lỗi `model_missing`.
- Cảnh báo `symlinks` / `unauthenticated requests` khi tải trên Windows là vô hại.

**Model bước 2 và 3 (TV2)** cũng tự tải ở lần chạy đầu, và cùng nằm trong `python/models/` (không đưa lên git):

| Bước | Model | Kích thước | Nơi lưu | Chạy offline |
|---|---|---|---|---|
| 2 – phục hồi | DRUNet (`deepinv`, `drunet_deepinv_color_finetune_22k`) | ~125 MB | `python/models/torch_hub/checkpoints/` | `$env:RESTORATION_BACKEND="nlm"` (Non-local Means, không cần model) |
| 3 – chiều sâu | `depth-anything/Depth-Anything-V2-Small-hf` | ~100 MB | `python/models/hf/` | `$env:DEPTH_BACKEND="pseudo"` (heuristic, chất lượng thấp) |

Thiếu model và không tải được → app báo `model_missing` kèm cách xử lý. Cả hai chạy trên CPU:
khoảng 3–19 giây/ảnh cho bước 2 và 1–4 giây/ảnh cho bước 3 (lần đầu thêm thời gian nạp model).

Lệnh hay dùng:

| Việc | Lệnh |
|---|---|
| Chạy toàn bộ test (không cần mô hình) | `python -m pytest python\tests -q` |
| Ghép ảnh clean S1–S4 (bước 1) | `python python\pipeline\stitching.py --all-clean` |
| Chạy các ca kiểm thử của TV1 | `python python\scripts\validate.py` |
| Đánh giá tìm kiếm với `queries.csv` (bước 4) | `python python\scripts\eval_retrieval.py` |
| Đánh giá phục hồi: PSNR/SSIM/thời gian, crop, ảnh sai khác (bước 2) | `python python\scripts\eval_restoration.py` |
| Hình minh hoạ chiều sâu: depth map, vùng chọn, biên, hiệu ứng (bước 3) | `python python\scripts\eval_depth.py` |
| Kết quả minh hoạ từng bước trên 3 bộ ảnh mẫu (mã 38) | `python python\scripts\make_showcase.py` |

Các thư mục **tự sinh khi chạy, không đưa lên git**: `python/models/` (weights),
`python/search_data/` (thư viện + chỉ mục tìm kiếm), `python/app/results/<mã phiên>/`.
Hướng dẫn chi tiết từng bước: [`python/pipeline/README.md`](python/pipeline/README.md) (ghép ảnh),
[`python/pipeline/RETRIEVAL.md`](python/pipeline/RETRIEVAL.md) (tìm kiếm),
[`python/app/README.md`](python/app/README.md) (web app, API).

## Cấu trúc thư mục

```
document_CuoiKi_XuLyAnh/
├── README.md                 # tổng quan, trạng thái theo phân công
├── docs/                     # đề bài (final-project.pdf), kế hoạch (Ke_hoach_do_an_cuoi_ky.xlsx), ghi chú
├── python/                   # toàn bộ mã nguồn Python
│   ├── requirements.txt
│   ├── app/                  # ứng dụng web Flask (app.py, templates/, static/, results/ của từng phiên)
│   ├── pipeline/             # thuật toán: stitching.py (TV1), restoration.py + depth.py (TV2),
│   │                         #   retrieval.py (TV3), errors.py, paths.py
│   ├── scripts/              # prepare_inputs.py (sinh bộ ảnh), validate.py (ca kiểm thử TV1)
│   └── tests/                # pytest: test_pipeline_contract.py, test_stitching.py, test_app.py
└── pictures/                 # chỉ chứa dữ liệu
    ├── input/                # bộ ảnh đầu vào (xem input/README.md)
    ├── output/
    └── results/              # kết quả minh họa: stitching/, tv1_validation/, restoration/, depth/, retrieval/
```

Mọi lệnh bên dưới chạy từ **thư mục gốc** repository. Quy định chia file và API giữa các thành viên: xem mục
**Quy định làm việc chung** ngay bên dưới.

## Quy định làm việc chung (bắt buộc)

Nhóm đã thống nhất: **`python/app/app.py` chỉ nhận request, gọi hàm trong
`python/pipeline/` và lưu kết quả.** Không viết thuật toán xử lý ảnh trong `app.py`.

### 1. Ai sở hữu file nào

| File | Bước | Phụ trách | Ghi chú |
|---|---|---|---|
| `python/pipeline/stitching.py` | 1 – căn chỉnh & hợp nhất | TV1 | ghép 1–3 ảnh, xử lý các trường hợp`accepted/rejected`, xử lý test case |
| `python/pipeline/restoration.py` | 2 – phục hồi | TV2 | baseline Gaussian+median; phương pháp nhóm DRUNet (nhiễu Gauss σ=25) |
| `python/pipeline/depth.py` | 3 – chiều sâu | TV2 | Depth Anything V2 Small + vùng chọn mềm (guided filter) + làm mờ hậu cảnh |
| `python/pipeline/retrieval.py` | 4 – tìm kiếm | TV3 | OpenCLIP `xlm-roberta-base-ViT-B-32`, fp16 – xem [`RETRIEVAL.md`](python/pipeline/RETRIEVAL.md) |
| `python/app/templates/`, `python/app/static/` | giao diện | TV3 | |
| `python/app/app.py` | route, nối pipeline | TV1 | Xử lý route Flask/Web API, nhận và kiểm tra ảnh tải lên, điều phối bốn bước pipeline, lưu kết quả và trả phản hồi cho giao diện. |
| `python/pipeline/errors.py`, `paths.py` | dùng chung | cả nhóm | đổi phải báo cả nhóm |

Chỉ sửa file của mình. Cần sửa file người khác thì nhắn người đó hoặc mở Pull Request để họ duyệt.

#### `app.py` làm gì, làm gì không

- **Dùng để:** cung cấp route Flask, đọc/kiểm tra file tải lên, gọi hàm ghép–phục hồi–chiều sâu–tìm kiếm, lưu ảnh/JSON và trả kết quả cho trình duyệt.
- **Không dùng để:** viết thuật toán ghép ảnh, PSNR/SSIM, depth map, lọc ảnh, embedding hoặc tìm kiếm; phần này thuộc các module trong `python/pipeline/`.
- Luồng tóm tắt: **request → giải mã ảnh → gọi pipeline 1–4 → lưu session/result → trả JSON hoặc file**.

### 2. API công khai (hợp đồng giữa các module)

`app.py` chỉ được gọi các tên dưới đây. Bên trong module được viết lại tuỳ ý,
nhưng **giữ nguyên tên hàm, tham số và kiểu trả về**.

```python
# Quy ước ảnh: numpy uint8, BGR, 3 kênh (H, W, 3). Mask/biên: uint8 (H, W), 0–255.

# stitching.py (TV1)
stitch_images(images, reference_index) -> StitchResult   # .panorama, .status, .message, .to_dict() ...

# restoration.py (TV2)
METHOD_INFO: dict                      # khoá bắt buộc: "baseline", "enhanced"
restore(image) -> {"baseline": img, "restored": img}     # "restored" là đầu vào bước 3 và 4
evaluate(clean, outputs: dict) -> {tên: {"psnr": float, "ssim": float}}

# depth.py (TV2)
METHOD_INFO: dict                      # khoá bắt buộc: "method"
estimate_depth(image) -> DepthResult   # .depth float32 [0,1] (1 = gần), .foreground_mask, .edges
apply_effect(image, depth, intensity: 0..1) -> (effect_img, soft_mask)
depth_to_color(depth) -> img;  save_depth(path, depth);  load_depth(path) -> depth

# retrieval.py (TV3)
METHOD_INFO: dict                      # khoá bắt buộc: "method", "short", "supported_languages"
list_collection() -> [{"file", "caption_en", "caption_vi"}, ...]
search(query, top_k) -> [{"id", "file", "origin", "score", ...}, ...]   # giảm dần theo score
add_image(path, meta) -> {"id", "file", "indexed", ...}  # app gọi sau mỗi lượt pipeline (ảnh đã phục hồi)
status() -> dict;  refresh_index(force=False) -> int
export_archive() -> bytes;  import_archive(data) -> dict;  library_file(name) -> Path
```

- Lỗi cần báo cho người dùng: `raise PipelineError("ma_loi", "Thông báo tiếng Việt")`
  (từ `pipeline.errors`). App tự trả JSON `{"error": {"code", "message"}}`.
  Ví dụ mã đang dùng: `empty_query`, `invalid_file`, `color_image_required`, `model_missing`.
- Đường dẫn lấy từ `pipeline.paths` (`PICTURES`, `COLLECTION_DIR`, `MODELS_DIR`…),
  không tự ghép `Path(__file__).parent...`.
- Muốn **đổi API** (thêm/đổi tham số, đổi kiểu trả về): báo cả nhóm trước, rồi sửa module +
  `app.py` + `python/tests/test_pipeline_contract.py` + mục này trong **cùng một commit**.

### 3. Test trước khi đẩy code

```powershell
python -m pytest python\tests -q
```

- `test_pipeline_contract.py` kiểm tra API ở mục 2; **phải luôn qua**.
- Thêm test cho phần mình trong `python/tests/test_<module>.py`.
- Không đẩy code làm hỏng test của người khác.

### 4. Git

- Mỗi người làm trên nhánh riêng: `tv1-...`, `tv2-restoration`, `tv3-retrieval`…
- Trước khi làm mỗi ngày: `git checkout main && git pull`, rồi `git merge main` vào nhánh của mình.
- Gộp vào `main` ít nhất **mỗi ngày một lần** (hạn chót 21/12): test qua → Pull Request → người
  khác xem nhanh → merge.
- Commit message ghi rõ người và việc, ví dụ `TV2: viec 15 - them NAFNet`.
- **Không commit**: weights/model (`python/models/`), thư mục kết quả mỗi lần chạy app
  (`python/app/results/<mã phiên>/`), file tạm Excel `~$*`, `__pycache__`.
  Kết quả minh hoạ để nộp đặt trong `pictures/results/`.
- **Không tự chạy lại** `python/scripts/prepare_inputs.py` rồi commit: dùng chung bộ ảnh đã có trên git
  để số đo của mọi người giống nhau.

### 5. Model và thư viện

- Thư viện mới thêm vào `python/requirements.txt` (kèm phiên bản tối thiểu) trong cùng commit.
- Weights tải tự động lần đầu chạy hoặc ghi rõ cách tải trong README của module; lưu vào
  `python/models/` (đã bỏ qua trong git). Thiếu model → `PipelineError("model_missing", ...)`,
  không để app bị crash.
- Bước 4 dùng OpenCLIP `xlm-roberta-base-ViT-B-32` (`laion5b_s13b_b90k`) nạp fp16, truy vấn tiếng Việt và
  tiếng Anh; phương án 2 là ViCLIP-OT (chỉ tiếng Việt). Chi tiết: `python/pipeline/RETRIEVAL.md`.
- Test mặc định chạy với backend `debug-caption` (không cần tải mô hình); backend này **không** được dùng để nộp.

## Trạng thái hiện tại đối chiếu workbook

Workbook tham chiếu: [`docs/Ke_hoach_do_an_cuoi_ky.xlsx`](docs/Ke_hoach_do_an_cuoi_ky.xlsx).
Đã rà soát workbook ngày 14/12/2026:

| Sheet | Trạng thái đang ghi trong workbook | Bằng chứng trong repository |
|---|---|---|
| Công việc | Ngày 15/12 TV2 đã cập nhật mã 12–21 (mã 12–15, 17–21 `Hoàn thành`; mã 16 `Đang làm` 60%). Các việc khác vẫn `Chưa làm`, 0% | Các việc stitching TV1 (mã 5–11) đã có code và test; các việc setup/integrate/bài nộp còn thiếu hoặc một phần. |
| Đối chiếu yêu cầu | `0 / 29` ý đạt; các dòng là `Chưa` | Có bằng chứng cho một phần yêu cầu của bước ghép ảnh, chưa đủ để đánh dấu các yêu cầu tích hợp toàn ứng dụng. |
| Kiểm thử | KT03 và KT09 `Đạt` (TV2; KT03 có ảnh chụp ở `pictures/results/screenshots/`, KT09 thử qua API); KT10 đã ghi kết quả một phần nhưng vẫn `Chưa chạy`; các ca khác còn `Chưa chạy` | KT05, KT06, KT12 đã chạy ở mức module stitching; ngày 15/12 web app chạy trọn 4 bước với 1 ảnh (KT03), truy vấn tiếng Anh và tiếng Việt đều trả đúng ảnh cà phê; ngày 16/12 KT01 (3 ảnh S02) và KT02 (2 ảnh S03) cũng chạy trọn 4 bước trên giao diện và đều `Đạt` (chưa có ảnh chụp màn hình). |

Các trạng thái trong Excel chưa được tự động sửa. Hãy cập nhật chúng sau khi
nhóm kiểm tra và đính kèm bằng chứng thực tế; không lấy test module thay cho
lượt chạy toàn ứng dụng.

## TV1 — phần đã làm và phần còn lại

### Đã có trong module stitching (công việc 5–11)

- Chọn SIFT + BFMatcher L2, Lowe ratio test và RANSAC với homography; lý do
  chọn và giới hạn được ghi trong [`python/pipeline/README.md`](python/pipeline/README.md).
- Tìm/so khớp đặc trưng cho 1–3 ảnh; lọc match và kiểm tra inlier.
- Warp, blend panorama và tạo `valid_mask`; trả `accepted`/`rejected` cùng lý do.
- Lưu hình match trước/sau lọc, inlier, `warp_overlay.jpg`, `valid_mask.png` và
  `summary.json`.
- Ảnh đơn bỏ qua bước ghép. Khi bị từ chối, CLI tương tác cho chọn ảnh tham
  chiếu khác để thử lại; Enter giữ ảnh hiện tại làm ảnh dự phòng.
- Có chế độ chạy ảnh clean của S1–S4 hàng loạt.

Mã nguồn chính: [`python/pipeline/stitching.py`](python/pipeline/stitching.py). Test tự động
nằm trong [`python/tests/test_stitching.py`](python/tests/test_stitching.py).

### Kết quả kiểm thử TV1 hiện có

`python -m pytest python\tests\test_stitching.py -v` đã chạy **35 tests passed**.
Runner các ca TV1 cũng báo PASS cho:

| Ca | Kết quả đã quan sát |
|---|---|
| KT02 — lượt đủ bốn bước với bộ 2 ảnh | Chưa xác nhận end-to-end vì bước 2–4 và ứng dụng web chưa tích hợp. |
| KT05 — hai ảnh khác cảnh | `rejected`; 5/26 inlier (19,2%); có thông báo nguyên nhân và ảnh tham chiếu dự phòng. |
| KT06 — overlap thấp | `rejected`; overlap 4,5%, thấp hơn ngưỡng 10%. |
| KT12 — ảnh xám PNG/JPEG | Cả hai bị từ chối với `color_image_required`. |

Report và hình chẩn đoán được tạo bởi [`python/scripts/validate.py`](python/scripts/validate.py)
tại `pictures/results/tv1_validation/`. Tuy nhiên, các ô KT05/06/12 trong workbook
vẫn ghi `Chưa chạy` cho đến khi nhóm điền kết quả, cách tiếp tục và ảnh chụp.

### TV1 còn cần làm

| Mã việc | Trạng thái theo code hiện có |
|---|---|
| 1 — cấu trúc repo/môi trường | Một phần: đã có mã, dữ liệu và hướng dẫn trong `pictures/`; chưa có đủ cấu trúc `app/`, `steps/`, `models/`, `data/`, `docs/` như workbook yêu cầu. |
| 27 — nối pipeline bốn bước | Chưa hoàn thành; cần hợp đồng I/O và module của TV2/TV3 trước khi tích hợp. |
| 28 — kiểm tra đầu vào/báo lỗi | Một phần: module ghép kiểm tra số ảnh, định dạng/đọc ảnh, kích thước và ảnh xám; lỗi truy vấn/model và luồng giao diện thuộc phần tích hợp. |
| 37 — README và bảng đóng góp | README chạy bước ghép đã có; còn cần bảng đóng góp chính thức và hướng dẫn chạy toàn ứng dụng/model. |
| 39 — báo cáo kiến trúc và bước căn chỉnh | README mô tả kỹ thuật; báo cáo PDF cuối cùng chưa được xác nhận. |
| 45 — đóng gói ZIP cuối | Chưa làm; thực hiện sau khi tích hợp, kiểm thử và hoàn tất báo cáo/slides/demo. |

## TV2 — phần đã làm và phần còn lại

### Đã có (công việc 12–21)

- **Kiểu hỏng chính: nhiễu Gauss σ=25** (mã 12), dùng cặp clean/noise có sẵn trong
  [`pictures/input`](pictures/input/README.md) (mã 13).
- **Bước 2 – [`restoration.py`](python/pipeline/restoration.py)** (mã 14–15, 17): baseline Gaussian 5×5 + median 3;
  phương pháp nhóm là DRUNet (`deepinv`), σ tự ước lượng (Immerkaer) nhân hệ số 1,6. Hệ số này được chỉnh
  trên 8 ảnh `noise/` vì ảnh đó đã lưu JPEG nên σ ước lượng bị thấp; vì vậy con số dưới đây hơi lạc quan.
  Hàm `ssim()` đã đổi sang SSIM chuẩn (cửa sổ Gaussian 11×11); số SSIM cũ không so sánh được.
- **Kết quả** (`pictures/results/restoration/metrics.md`, trung bình 8 cặp ảnh):

  | | PSNR (dB) | SSIM | Thời gian (CPU) |
  |---|---|---|---|
  | Ảnh nhiễu | 23,55 | 0,426 | – |
  | Baseline | 27,58 | 0,758 | ~0 s |
  | Non-local Means | 27,41 | 0,725 | 0,5 s |
  | DRUNet | 32,11 | 0,873 | 11,4 s |

- **Bước 3 – [`depth.py`](python/pipeline/depth.py)** (mã 18–21): Depth Anything V2 Small → vùng chọn mềm
  (Otsu + smoothstep + guided filter) → làm mờ hậu cảnh nhiều tầng, cường độ 0–1. Hình minh hoạ ở
  `pictures/results/depth/`.
- **Test:** [`test_restoration.py`](python/tests/test_restoration.py), [`test_depth.py`](python/tests/test_depth.py);
  toàn bộ `python -m pytest python\tests -q` → 69 passed, 1 skipped (15/12).
- **Chạy thử web app (15/12, tắt mô hình tìm kiếm):** 1 ảnh nhiễu và bộ 3 ảnh S02 chạy được bước 1–3; thanh trượt
  hiệu ứng cập nhật ảnh; các ca lỗi E01, E03, E04, E08 và truy vấn trống báo đúng mã lỗi.

### TV2 còn cần làm

| Mã việc | Còn thiếu |
|---|---|
| 16 — so sánh trực quan | Xong ở mức module và giao diện: hàm `restoration.comparison()` và web app hiện crop phóng to (ảnh hỏng · baseline · enhanced · ảnh sạch) cùng ảnh sai khác khi có ảnh sạch cùng tỉ lệ khung. Nhãn "Enhanced (NLM)" đã sửa thành tên phương pháp thật. Lưu ý: phần nối vào `app.py`, `index.html`, `app.js`, `style.css` là file của TV3, TV2 chỉ thêm (không sửa logic cũ); TV3 cần xem lại diff khi gộp. |
| 38 — dữ liệu và kết quả minh họa | Đã có `python/scripts/make_showcase.py` và kết quả ở `pictures/results/showcase/` (3 bộ: 1, 2, 3 ảnh; ảnh từng bước và `overview.jpg`); nguồn ảnh ở `pictures/input/README.md`. Còn: ảnh chụp màn hình KT01/KT02 (chụp tay), 1–2 bộ ảnh tự chụp nếu kịp. |
| 40 — báo cáo phục hồi và chiều sâu | Đã có bản nháp [`docs/BaoCao_TV2_PhucHoi_ChieuSau.docx`](docs/BaoCao_TV2_PhucHoi_ChieuSau.docx) (~3,5 trang). Còn: nhóm đọc lại, kiểm tra tài liệu tham khảo, đánh số lại hình/bảng khi gộp (mã 42). |
| 43 — slides | Đã có khung 14 slide [`docs/Slides_Nhom203_Khung.pptx`](docs/Slides_Nhom203_Khung.pptx), phần bước 2–3 điền đủ số liệu và hình. TV1 điền bước 1 và tình huống lỗi, TV3 điền bước 4 và demo, cả nhóm điền họ tên–MSSV rồi xuất PDF. |
| 42 — tổng hợp báo cáo PDF | Đã có bản tổng hợp [`docs/BaoCao_Nhom203_TongHop.pdf`](docs/BaoCao_Nhom203_TongHop.pdf) (8 trang nội dung + 1 trang tài liệu tham khảo; nguồn `.docx` cùng thư mục). Phần bước 1 và 4 do TV2 viết từ README và kết quả chạy của TV1/TV3, cần hai bạn rà lại; còn điền họ tên–MSSV, kiểm tra tài liệu tham khảo. |
| KT10 | Thử xoá weights DRUNet/Depth trên giao diện; chụp màn hình vào sheet "Kiểm thử". KT03 đã đạt (15/12). |
| KT01, KT02 | Đã chạy `Đạt` ngày 16/12; còn thiếu ảnh chụp màn hình để dán vào sheet "Kiểm thử" và slides. |

> Ghi chú bàn giao TV2 ↔ TV3 (file TV3 đã bị sửa, số liệu bước 4 TV2 viết thay, việc chờ TV3): [`docs/BAN_GIAO_TV3.md`](docs/BAN_GIAO_TV3.md).

## Công việc tiếp theo cho TV3

Theo sheet “Công việc”, TV3 phụ trách giao diện và tìm kiếm:

1. Chốt framework web và hợp đồng đầu vào/đầu ra bốn bước (mã 2); chuẩn bị
   collection có nguồn rõ ràng (mã 4).
2. Chọn mô hình ảnh–văn bản và ngôn ngữ truy vấn (mã 22); lập chỉ mục,
   tìm top-K, lưu/nạp lại index và đánh giá truy vấn (mã 23–26).
3. Làm giao diện tải 1–3 ảnh/chọn cấu hình (mã 30), hiển thị tiến trình/kết quả
   từng bước (mã 31), rồi nối slider hiệu ứng và ô tìm kiếm (mã 32).
4. Triển khai hoặc chuẩn bị bản local/video khi hosting không khả dụng (mã 33,
   44); hoàn thiện phần báo cáo tìm kiếm/hướng dẫn sử dụng (mã 41).

## Tích hợp và nghiệm thu chung

- TV1 tích hợp bước ghép (mã 27) sau khi TV2/TV3 thống nhất kiểu dữ liệu cho
  ảnh, mask, metadata, trạng thái và đường dẫn đầu ra.
- Sau tích hợp, cả nhóm chạy KT01/KT02 (đủ bốn bước), KT03/KT04 nếu phù hợp,
  rồi chạy toàn bộ tình huống lỗi; ghi kết quả và chụp ảnh vào sheet “Kiểm thử”.
- TV1 phụ trách kiểm tra nhiều dòng trong sheet “Đối chiếu yêu cầu”, nhưng các
  dòng 8–10, 12–14, 18, 21, 22 và 27 gồm phục hồi, chiều sâu, search, web,
  demo/tình huống lỗi và slides. Chỉ đánh dấu đạt sau khi module của thành viên
  phụ trách đã tích hợp và có bằng chứng kiểm chứng.
- Hoàn tất báo cáo, slides, video/deploy theo điều kiện nộp; sau đó kiểm tra
  lại đủ 29 yêu cầu rồi mới đóng gói mã việc 45.

## Cài đặt và chạy bước ghép

Từ PowerShell tại thư mục gốc:

```powershell
python -m pip install -r python\requirements.txt
python -m pip install pytest
```

Ghép tất cả ảnh clean S1–S4:

```powershell
python python\pipeline\stitching.py --all-clean
```

Kết quả nằm trong `pictures\results\stitching\S1` đến `S4`. Chạy các ca kiểm thử
được giao cho TV1 và ghi report:

```powershell
python -m pytest python\tests\test_stitching.py -v
python python\scripts\validate.py
```

Report KT05/06/12 nằm ở `pictures\results\tv1_validation\report.json`; mỗi ca
có thêm summary/diagnostics riêng. Chi tiết cách chạy API và dữ liệu mẫu nằm
trong [`python/pipeline/README.md`](python/pipeline/README.md) và
[`pictures/input/README.md`](pictures/input/README.md).
