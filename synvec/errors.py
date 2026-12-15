"""Lỗi chung của SynVec."""


class BadRequest(ValueError):
    """Lỗi do đầu vào của người gọi (trả 400 qua mạng)."""


class Unavailable(RuntimeError):
    """Bộ sưu tập tạm thời hoặc hiện không phục vụ được (trả 503 qua mạng)."""
