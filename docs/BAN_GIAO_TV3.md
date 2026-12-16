# Ghi chú bàn giao giữa TV2 và TV3

Cập nhật 16/12/2026. File này liệt kê **mọi chỗ phần của TV2 chạm vào hoặc phụ thuộc phần của TV3**, và việc TV3 cần làm tiếp.
Toàn bộ phần của TV2 nằm trên nhánh **`Phúc-Hoàng`**.

## 0. Bắt đầu (TV3 làm theo thứ tự)

```powershell
git clone https://github.com/TUANNTLAP/document_CuoiKi_XuLyAnh.git
cd document_CuoiKi_XuLyAnh
git checkout Phúc-Hoàng
python -m pip install -r python\requirements.txt pytest
python python\app\app.py
```

- Mở http://127.0.0.1:5000. Đợi góc trên bên phải chuyển sang **Sẵn sàng** (lần đầu phải tải model: DRUNet ~125 MB, Depth Anything ~100 MB,
  OpenCLIP ~1,4 GB; model không nằm trên git). Cần mạng ở lần chạy đầu.
- Sau khi app báo Sẵn sàng (model đã tải), tắt app (Ctrl+C) rồi chạy `python -m pytest python\tests -q`. Mong đợi: 83 passed, 1 skipped.
  Chạy test khi chưa có model Depth Anything và không có mạng thì 3 test chiều sâu sẽ lỗi `model_missing`.
- Đề bài: `docs/De_bai_final-project.pdf`. File PDF của báo cáo có thể cũ hơn file `.docx`: xuất lại PDF trước khi nộp.
- Xem tiến độ TV2: mở `docs/tien_do_TV2.html`. Báo cáo: `docs/BaoCao_Nhom203_TongHop.pdf` (sửa ở file `.docx`). Slides: `docs/Slides_Nhom203_Khung.pptx`.

## 0b. Việc còn lại cần TV3

1. Rà lại báo cáo mục 6, phần tìm kiếm ở mục 7, dòng TV3 trong bảng phân công.
2. Bổ sung slide 10, 11, 14 và thẻ "Tìm ảnh" ở slide 13; làm link web hoặc video demo.
3. Bàn giao mã và kết quả cuối của bước 4; chạy lại `python python\scripts\eval_retrieval.py`, cập nhật Bảng 4 và slide 10.
4. Chạy lại KT01–KT03 trên giao diện mới, chụp màn hình cho sheet "Kiểm thử" và slide 11–12.
5. Báo cáo và slides **chưa** nhắc tới giao diện mới và việc cắt viền đen ảnh ghép (mục 1b, 1c bên dưới): cần bổ sung.
6. Điền họ tên, MSSV của cả nhóm; kiểm tra các tài liệu tham khảo (mới tra DeepInverse, DRUNet, Depth Anything V2).

## 1. File của TV3 mà TV2 đã sửa (TV3 xem diff khi gộp)

Chỉ **thêm**, không đổi logic cũ của bước 4. Lý do: đưa mã 16 (crop phóng to và ảnh sai khác) lên giao diện.

| File | Thay đổi |
|---|---|
| `python/app/app.py` | `+14 dòng`: nhớ ảnh sạch (`clean_image`), gọi `restoration.comparison()`, ghi `compare_crops.png`, `diff_baseline.png`, `diff_restored.png`, thêm các khoá này vào `images` và thêm `crop_box`, `clean_note` vào `restoration` của JSON trả về |
| `python/app/templates/index.html` | `+2 dòng`: `<div id="compareImages">` và `<p id="compareNote">` trong khung phục hồi |
| `python/app/static/app.js` | Hàm `card()` nhận thêm class; nhãn ảnh phục hồi đổi từ `Enhanced (NLM)` thành `Enhanced · <tên phương pháp>`; vẽ dải crop và 2 ảnh sai khác |
| `python/app/static/style.css` | `+2 dòng`: lớp `.image-card.wide` |
| `python/tests/test_app.py` | `+2 test` cho mã 16 (chạy với `RESTORATION_BACKEND=nlm`, `DEPTH_BACKEND=pseudo`) |

Nếu TV3 cũng đang sửa 4 file này, nên gộp nhánh `tv2-restoration` trước hoặc làm cùng lúc để tránh xung đột.

### 1b. Thiết kế lại giao diện và sửa lỗi "bị treo" (thay thế mô tả "chỉ thêm" ở trên)

Sau đó TV2 **viết lại toàn bộ** `templates/index.html`, `static/style.css`, `static/app.js` (bố cục 2 cột, kéo thả, ảnh mẫu, thanh tiến trình,
tab kết quả, so sánh trước/sau). Khi gộp, TV3 nên lấy bản của TV2 rồi thêm phần của mình lên, không gộp từng dòng.

Trong `app.py`:
- Mỗi lúc chỉ chạy một lượt pipeline; lượt thứ hai nhận HTTP 429 `busy` (nhiều lượt chồng nhau trên CPU là nguyên nhân app trông như treo).
- Route mới `/api/progress/<job>` và `/api/samples/<path>`.
- Khi mở app, nạp sẵn mô hình bước 2–4 ở luồng nền (khoảng 1–2 phút).
- Tắt `debug=True`: bộ tự nạp lại khởi động lại máy chủ giữa lượt chạy khi mã nguồn đổi. Sửa code xong phải tự khởi động lại app.

### 1c. Tách chức năng (16/12, TV1 cũng cần biết)

- Giao diện có 2 chế độ: "Một lượt 4 bước" và "Từng chức năng". Cả hai gọi `/api/pipeline` từng bước với `steps=stitch|restore|depth|index`
  và `session` để nối tiếp. Không gửi `steps` thì vẫn chạy đủ 4 bước như cũ.
- Tab Ghép ảnh hiện thêm cặp điểm trước lọc, sau ratio test và inlier (đề bài yêu cầu, trước đó giao diện chưa có).
- Ghép thất bại thì dừng lại cho người dùng bấm "Chỉ xử lý ảnh tham chiếu".
- **TV1:** ảnh ghép được cắt viền đen trước bước 2 bằng module mới `python/pipeline/cropping.py` (không sửa `stitching.py`).
  Bỏ chọn "Cắt viền đen của ảnh ghép" để giữ nguyên. Báo cáo mục bước 1 nên nhắc tới.
- Số liệu và ảnh trong báo cáo/slides chạy trên ảnh ghép chưa cắt viền; nếu chụp lại màn hình thì dùng giao diện mới.

## 2. Phần TV2 viết thay cho TV3 (TV3 cần rà lại)

Viết từ `python/pipeline/RETRIEVAL.md`, `pictures/results/retrieval/report.md` và các lượt chạy thật ngày 15–16/12.

| Nơi | Nội dung | Số liệu hiện đang dùng |
|---|---|---|
| Báo cáo `docs/BaoCao_Nhom203_TongHop.docx`, mục 6 | Bước 4: mô hình, lập chỉ mục, kết quả, hạn chế | EN: 5 câu, Recall@1 0,8, Recall@5 1,0, MRR 0,90. VI: 5 câu, 0,6, 1,0, 0,80. JA: 1 câu. Chỉ mục 24 ảnh, 226 s. Điểm cao nhất của câu không có đáp án 0,069 |
| Báo cáo, mục 7 | Phần tìm kiếm trong KT01, KT02, KT03 | Các điểm 0,258 / 0,204 / 0,24–0,26 |
| Báo cáo, Bảng 7 | Dòng TV3 (phân công) | Cần họ tên và MSSV |
| Slides `docs/Slides_Nhom203_Khung.pptx` | Slide 10 (bước 4), 11 (demo), 14 (phân công), thẻ "Tìm ảnh" ở slide 13 | Như trên |

**Khi TV3 chạy lại `eval_retrieval.py` hoặc đổi mô hình/chỉ mục**: cập nhật Bảng 4, đoạn nêu các ca sai ở hạng 1, con số 226 s và 0,069
trong báo cáo (sửa trực tiếp trong `.docx` rồi xuất lại PDF), và bảng ở slide 10.

## 3. Việc chỉ TV3 làm được

- Link web công khai chạy trực tiếp, hoặc ứng dụng chạy local kèm video (đề bài mục 5.4). Slide 11 đang để `[TV3 bổ sung]`.
- Ảnh chụp màn hình bước 4 ở các lượt KT01, KT02 (hiện mới có KT03 ở `pictures/results/screenshots/`).
- Quyết định thư viện tìm kiếm khi demo: `python/search_data/` đang có nhiều ảnh trùng từ các lượt thử; nên xoá trước khi demo thật.
- Họ tên, MSSV và phần mô tả đóng góp của TV3.
- Rà lại hạn chế của bước 4 trong báo cáo (mục 6.4) cho đúng thực tế.

## 4. Chuyện đã xảy ra với file của TV3 (để TV3 biết)

- Ngày 15/12 TV2 chạy `python python\scripts\eval_retrieval.py` để tải mô hình và kiểm tra, nên **đã ghi đè** `pictures/results/retrieval/report.md`
  và `report.json` trong thư mục làm việc. Trong nhánh `tv2-restoration` hai file này đã được **khôi phục về bản gốc của repo**, nên Pull Request của TV2 không đổi chúng.
- Tải OpenCLIP (~1,4 GB) vào `python/models/open_clip/` trên máy TV2 để chạy trọn 4 bước; không đưa lên git.
- Mỗi lượt chạy pipeline của TV2 thêm ảnh vào `python/search_data/` trên máy TV2 (không đưa lên git).

## 5. Phụ thuộc kỹ thuật TV3 nên biết

- `python/requirements.txt` có thêm `deepinv>=0.3` (DRUNet) cho bước 2.
- Bước 2 và 3 tự tải model ở lần chạy đầu (DRUNet ~125 MB vào `python/models/torch_hub/`, Depth Anything ~100 MB vào `python/models/hf/`). Biến môi trường chạy offline:
  `RESTORATION_BACKEND=nlm`, `DEPTH_BACKEND=pseudo`.
- Một lượt chạy bộ 3 ảnh trên CPU mất khoảng 1–1,5 phút (DRUNet và Depth chiếm phần lớn), một ảnh nhỏ khoảng 20 giây. Nếu deploy lên host yếu, nên đặt hai biến trên hoặc dùng video demo.
- Khi thiếu model, bước 2/3 trả `model_missing` (HTTP 400) giống bước 4 (KT10 đã thử, đạt).

## 6. Checklist sau khi TV3 bàn giao (việc của TV2)

- [ ] Gộp diff mục 1, chạy `python -m pytest python\tests -q` (kỳ vọng 76 passed, 1 skipped; số có thể khác nếu TV3 thêm test).
- [ ] Chạy lại `eval_retrieval.py` với bản của TV3 và cập nhật Bảng 4 trong báo cáo, slide 10.
- [ ] Chạy lại KT01, KT02, KT03 trên giao diện với bản cuối, chụp tay ảnh màn hình.
- [ ] Điền họ tên, MSSV (báo cáo Bảng 7, slide 1 và 14), thay `[TV3 bổ sung]` ở slide 11.
- [ ] Xuất lại PDF báo cáo và slides, kiểm tra báo cáo không quá 10 trang nội dung.
- [ ] Cập nhật mã 42 và 43 trong Excel; báo TV1 đóng gói `final_group_203.zip`.
