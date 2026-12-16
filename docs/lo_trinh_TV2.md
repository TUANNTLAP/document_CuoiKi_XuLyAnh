# Lộ trình TV2 – Phục hồi ảnh + Xử lý theo chiều sâu

Hôm nay 15/12/2026, hạn nộp 21/12/2026 (giai đoạn 2 của kế hoạch: 15–17/12).
Việc của TV2 theo workbook: mã 12–21 (kỹ thuật), 38, 40 (bài nộp), 42, 43 (tổng hợp báo cáo + slides).

## Nguyên tắc (từ README của TV1)
- Chỉ sửa `python/pipeline/restoration.py`, `python/pipeline/depth.py`. Không viết thuật toán trong `app.py`.
- Giữ nguyên API: `restore()`, `evaluate()`, `METHOD_INFO`, `estimate_depth()`, `apply_effect()`,
  `depth_to_color()`, `save_depth()`, `load_depth()`.
- Nhánh riêng `tv2-restoration`; test `python -m pytest python\tests -q` phải qua trước khi PR.
- Model đặt trong `python/models/` (không commit); thiếu model → `PipelineError("model_missing", ...)`.

## Giai đoạn A – 15/12 (hôm nay): chốt hướng + baseline
| Việc | Mã | Ra gì |
|---|---|---|
| Chạy thử app + test, đọc `pictures/input/README.md` | – | Môi trường chạy được |
| Chốt kiểu hỏng chính: **nhiễu Gauss σ=25** (đề xuất; `restoration.py` đã khai `degradation: noise`, có sẵn `pictures/input/*/noise/`) | 12 | 1 đoạn lý do cho báo cáo |
| Dùng cặp clean/noise có sẵn (không chạy lại `prepare_inputs.py`) | 13 | Danh sách cặp dùng để đo |
| Baseline cổ điển: Gaussian/median hoặc bilateral, tinh chỉnh tham số | 14 | `baseline_denoise()` |

## Giai đoạn B – 16/12: phương pháp thứ hai + đo đạc
| Việc | Mã | Ra gì |
|---|---|---|
| Phương pháp 2: nếu muốn nhẹ → NLM/BM3D; nếu muốn ăn điểm → mô hình học sâu (NAFNet / Restormer / SwinIR denoise), ghi nguồn + cách tải weights | 15 | `enhanced_denoise()`; weights trong `python/models/` |
| `evaluate()` tính PSNR/SSIM + đo thời gian chạy từng phương pháp | 17 | Bảng PSNR/SSIM/thời gian trên S01–S04 + single |
| Script xuất crop phóng to + ảnh sai khác so với ảnh sạch | 16 | Hình cho báo cáo (lưu `pictures/results/restoration/`) |

## Giai đoạn C – 17/12: chiều sâu
| Việc | Mã | Ra gì |
|---|---|---|
| Thay pseudo-depth bằng **Depth Anything V2 Small** (hoặc MiDaS small) qua `transformers` (đã có trong requirements), chuẩn hoá về float32 [0,1], 1 = gần; fallback offline giữ bản cũ nếu thiếu model | 18 | `estimate_depth()` |
| Vùng chọn mềm: ngưỡng depth + feather/guided filter; trích biên | 19 | `foreground_mask`, `edges` |
| Hiệu ứng làm mờ hậu cảnh, cường độ 0–1 (slider của TV3 gọi `/api/effect`) | 20 | `apply_effect()` |
| Lưu/hiển thị depth map, mask, biên; ảnh phục hồi và ảnh hiệu ứng lưu riêng | 21 | Đã có route, chỉ cần kiểm tra |
| Viết test `python/tests/test_restoration.py`, `test_depth.py` | – | Test qua cùng contract |

## Giai đoạn D – 18–19/12: tích hợp + minh hoạ
- Phối hợp TV1 (nối pipeline) và TV3 (slider, hiển thị) – chạy KT01/KT02/KT03 (một ảnh), KT09, KT10 (thiếu model).
- Chụp ảnh/kết quả minh hoạ từng bước vào `pictures/results/` (mã 38).
- Cập nhật sheet "Kiểm thử" và "Đối chiếu yêu cầu" với bằng chứng.

## Giai đoạn E – 19–20/12: báo cáo + slides
- Mã 40: viết phần bước 2–3 (lựa chọn kỹ thuật, bảng baseline vs phương pháp nhóm, hình, hạn chế).
- Mã 42: tổng hợp báo cáo PDF (tối đa 10 trang nội dung, tham khảo/phụ lục tính riêng) – nhận phần của TV1 (kiến trúc, căn chỉnh) và TV3 (tìm kiếm, hướng dẫn).
- Mã 43: slides PDF (bài toán, pipeline, kỹ thuật, kết quả, demo, hạn chế).

## Giai đoạn F – 21/12: rà soát, TV1 đóng gói `final_group_203.zip`.

## Rủi ro cần lưu ý
- Mô hình sâu chạy CPU có thể chậm → đo thời gian, cân nhắc giảm kích thước ảnh hoặc chỉ dùng cho crop.
- Weights lớn không đưa lên git → ghi cách tải trong README module.
- Bước 4 của TV3 dùng ảnh đã phục hồi → chất lượng `restored` ảnh hưởng điểm tìm kiếm.
