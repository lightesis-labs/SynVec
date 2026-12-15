"""Tìm từ khoá và tìm lai (vector + từ khoá): kiểm tra đầu vào và trộn hai bảng xếp hạng.

Từ khoá được tìm trong chỉ mục FTS5 của kho (store.py), tính điểm BM25. Một từ khoá là một đoạn chữ ngăn bởi dấu cách;
phần còn lại (bỏ dấu, hoa/thường, tách từ bên trong) do bộ tách từ Unicode của SQLite lo, không có danh sách từ theo
ngôn ngữ nào ở đây.

Tìm lai trộn bảng xếp hạng theo vector và bảng xếp hạng theo từ khoá bằng RRF (reciprocal rank fusion): điểm của một
hàng = tổng trọng số / (RRF_C + hạng). RRF chỉ dùng hạng nên không cần quy đổi điểm cosine và điểm BM25 về chung một
thước đo. Hàng chỉ có ở một bảng vẫn vào kết quả.
"""
import math

RRF_C = 60
MAX_TERMS, MAX_QUERY_CHARS = 64, 4096
MODES = ("any", "all")


class KeywordError(ValueError):
    """Đầu vào từ khoá sai (collection.py đổi thành BadRequest)."""


def split_terms(query):
    if not isinstance(query, str):
        raise KeywordError("từ khoá phải là chuỗi")
    if len(query) > MAX_QUERY_CHARS:
        raise KeywordError(f"từ khoá dài quá {MAX_QUERY_CHARS} ký tự")
    try:
        query.encode()
    except UnicodeEncodeError:
        raise KeywordError("từ khoá có ký tự không dùng được (nửa cặp UTF-16)") from None
    terms = query.split()
    if not terms:
        raise KeywordError("thiếu từ khoá")
    if len(terms) > MAX_TERMS:
        raise KeywordError(f"tối đa {MAX_TERMS} từ khoá")
    return terms


def check_mode(mode):
    if mode not in MODES:
        raise KeywordError('mode phải là "any" (khớp một từ là đủ) hoặc "all" (khớp mọi từ)')
    return mode


def check_weight(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise KeywordError(f"{name} phải là số không âm")
    return float(value)


def fuse(vector_hits, keyword_hits, k, vector_weight, keyword_weight):
    """Trộn hai danh sách kết quả (mỗi phần tử có id, score, columns; đã xếp tốt nhất trước). Trả về tối đa k phần
    tử xếp (điểm RRF giảm, id tăng), thêm vector_score / keyword_score (None nếu hàng không có ở bảng đó)."""
    if vector_weight == 0 and keyword_weight == 0:
        raise KeywordError("hai trọng số không được cùng bằng 0")
    merged = {}
    for source, weight, hits in (("vector_score", vector_weight, vector_hits),
                                 ("keyword_score", keyword_weight, keyword_hits)):
        for rank, h in enumerate(hits, 1):
            row = merged.setdefault(h["id"], dict(id=h["id"], score=0.0, columns=h["columns"],
                                                  vector_score=None, keyword_score=None))
            row["score"] += weight / (RRF_C + rank)
            row[source] = h["score"]
    ranked = sorted(merged.values(), key=lambda r: (-r["score"], r["id"]))
    return ranked[:k]
