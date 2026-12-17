"""Bộ nhớ đệm kết quả tìm cho câu hỏi lặp. Kết quả giống hệt lần tính trước, chỉ không tính lại.

Mỗi bộ sưu tập có một số phiên bản tăng mỗi khi chỉ mục hay cấu hình đổi (ghi, xoá, dọn, gom cụm, chương trình điểm).
Một kết quả chỉ được cất khi phiên bản không đổi từ lúc bắt đầu tính đến lúc cất, và chỉ được trả khi phiên bản
hiện tại bằng phiên bản lúc cất; nên người hỏi không bao giờ thấy kết quả cũ hơn lần ghi gần nhất.
Khoá riêng, không dùng khoá chỉ mục của bộ sưu tập (chờ khoá chỉ mục làm câu hỏi lỡ lượt gộp).
"""
import copy
import threading
from collections import OrderedDict


_ATOMS = (str, int, float, bool, bytes, type(None))


def _clone(x):
    """Bản sao sâu của kết quả (dict/list/tuple của số, chữ...), nhanh hơn copy.deepcopy ~5 lần; kiểu lạ thì deepcopy."""
    t = type(x)
    if t in _ATOMS:
        return x
    if t is dict:
        return {k: _clone(v) for k, v in x.items()}
    if t is list:
        return [_clone(v) for v in x]
    if t is tuple:
        return tuple(_clone(v) for v in x)
    return copy.deepcopy(x)


class ResultCache:
    def __init__(self, entries):
        self.entries = int(entries)
        self.items = OrderedDict()          # khoá -> (phiên bản, kết quả)
        self.lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, key, version):
        """Bản sao kết quả đã cất cho đúng phiên bản này, hoặc None."""
        with self.lock:
            entry = self.items.get(key)
            if entry is None or entry[0] != version:
                self.misses += 1
                return None
            self.items.move_to_end(key)
            self.hits += 1
            found = entry[1]
        return _clone(found)

    def put(self, key, version, current, value):
        """Cất bản sao của kết quả tính ở phiên bản `version`; bỏ qua nếu `current` (phiên bản bây giờ) đã khác."""
        if version != current:
            return
        stored = _clone(value)
        with self.lock:
            self.items[key] = (version, stored)
            self.items.move_to_end(key)
            while len(self.items) > self.entries:
                self.items.popitem(last=False)

    def stats(self):
        with self.lock:
            return dict(entries=len(self.items), hits=self.hits, misses=self.misses)
