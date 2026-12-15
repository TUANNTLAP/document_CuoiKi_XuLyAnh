"""Các bước xử lý ảnh của pipeline. app.py chỉ gọi API công khai của từng module.

    stitching.py    Bước 1 – căn chỉnh & hợp nhất          (TV1)
    restoration.py  Bước 2 – phục hồi ảnh                   (TV2)
    depth.py        Bước 3 – xử lý theo chiều sâu           (TV2)
    retrieval.py    Bước 4 – tìm ảnh bằng câu mô tả         (TV3)
    errors.py       PipelineError(code, message) dùng chung
    paths.py        đường dẫn dùng chung (pictures/, models/)
"""
