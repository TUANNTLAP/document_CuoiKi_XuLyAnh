# Bước 4 – Tìm ảnh bằng câu mô tả (TV3)

Module: `python/pipeline/retrieval.py` · Test: `python/tests/test_retrieval.py` ·
Đánh giá: `python/scripts/eval_retrieval.py`

## Mô hình (việc 22)

| | |
|---|---|
| Mô hình | OpenCLIP `xlm-roberta-base-ViT-B-32`, weights `laion5b_s13b_b90k` (giấy phép MIT) |
| Bộ mã hoá ảnh | ViT-B/32, ảnh 224×224 |
| Bộ mã hoá văn bản | XLM-RoBERTa base – **cùng một mô hình** với bộ mã hoá ảnh, huấn luyện chung trên LAION-5B |
| Độ chính xác | fp16 (nửa độ chính xác). Trên CPU không hỗ trợ phép tính fp16, module tự chuyển sang fp32 và ghi rõ trong `/api/status` |
| Ngôn ngữ truy vấn hỗ trợ | **Tiếng Việt, tiếng Anh**. Ngôn ngữ khác không kiểm chứng (ghi vào phần hạn chế) |
| Điểm tương đồng | cosine giữa vector ảnh và vector câu (đã chuẩn hoá L2), trong khoảng [-1, 1]; với CLIP thường 0,1–0,35 |
| Dung lượng | checkpoint tải về ~1,46 GB (lưu ở `python/models/`, không đưa lên git); nạp fp16 ~0,7 GB RAM |
| Phương án 2 | ViCLIP-OT (`minhnguyent546/ViCLIP-OT`, GPL-3.0) – chỉ tiếng Việt: `RETRIEVAL_BACKEND=viclip-ot` |

Không dùng M-CLIP (bộ mã hoá văn bản đa ngôn ngữ ghép với CLIP ảnh của OpenAI) vì hai phần không
thuộc cùng một mô hình như đề yêu cầu.

## Cài đặt và chạy

```powershell
python -m pip install -r python\requirements.txt
python python\scripts\eval_retrieval.py          # lần đầu tải mô hình (~1,5 GB), sau đó chạy offline
python python\app\app.py                          # mở http://127.0.0.1:5000
```

Biến môi trường (tuỳ chọn): `RETRIEVAL_BACKEND` = `openclip` (mặc định) | `viclip-ot` | `debug-caption`;
`RETRIEVAL_PRECISION` = `fp16` (mặc định) | `fp32`; `RETRIEVAL_DATA_DIR` = nơi lưu thư viện + chỉ mục.

`debug-caption` chỉ dùng cho test khi chưa có mô hình (mã hoá "ảnh" từ caption) – **không dùng để nộp/demo**.

## Lập chỉ mục (việc 23) và lưu/nạp lại (việc 25)

- Chỉ mục gồm 20 ảnh `pictures/input/collection/` + mọi ảnh pipeline thêm vào.
- Sau mỗi lượt chạy pipeline, app thêm **ảnh đã phục hồi** (mặc định) vào thư viện; tick
  "lập chỉ mục cả ảnh hiệu ứng" để thêm cả ảnh có hiệu ứng.
- Dữ liệu nằm ở `python/search_data/` (bỏ qua trong git):
  `library/images/`, `library/library.json`, `index/<backend>/embeddings.npy + ids.json + info.json`.
- Khởi động lại app: vector được nạp từ đĩa, **không mã hoá lại**; ảnh nào chưa có vector (ví dụ
  thêm lúc mô hình chưa sẵn sàng) sẽ tự được mã hoá ở lần tìm tiếp theo. Đổi mô hình → chỉ mục cũ tự bị bỏ.
- Xuất/nhập: nút "Xuất bộ sưu tập + chỉ mục (ZIP)" / "Nhập bộ sưu tập ZIP" trên giao diện
  (`GET /api/library/export`, `POST /api/library/import`). ZIP chứa ảnh thư viện, `library.json` và
  vector; nhập lại cùng mô hình thì dùng luôn vector, không mã hoá lại.

## Tìm kiếm (việc 24)

`POST /api/search` với `{"query": "...", "top_k": 5}` → danh sách cảnh, mỗi cảnh có `score`,
`origin` (`collection` | `library`), `kind` (`restored` | `effect`), `session`, `url`.

| Lỗi | Mã | HTTP |
|---|---|---|
| Câu trống / chỉ khoảng trắng | `empty_query` | 400 |
| Chưa cài thư viện / chưa tải được mô hình | `model_missing` | 503 |
| ZIP nhập không hợp lệ | `invalid_archive` | 400 |

## Đánh giá (việc 26)

```powershell
python python\scripts\eval_retrieval.py --degradation noise --top-k 5
```

Script ghép + phục hồi ảnh hỏng của S01–S04 giống app, thêm vào chỉ mục cùng bộ sưu tập, chạy
`pictures/input/queries.csv` và ghi `pictures/results/retrieval/report.md` + `report.json`
(Recall@1, Recall@K, MRR theo ngôn ngữ; top-3 kèm điểm của từng câu; thời gian lập chỉ mục).
Nên chạy thêm với `--degradation blur` để so sánh khi ảnh phục hồi kém.
