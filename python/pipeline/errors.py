"""Lỗi dùng chung: mọi lỗi cần báo cho người dùng đều mang một mã (code) ngắn."""
from __future__ import annotations


class PipelineError(ValueError):
    """Lỗi đầu vào/cấu hình hiển thị cho người dùng (ví dụ: empty_query, model_missing).

    App trả về JSON {"error": {"code": ..., "message": ...}} với HTTP 400.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
