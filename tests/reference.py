"""Bản tham chiếu độc lập (NumPy thuần) cho ngữ nghĩa tìm kiếm của SynVec.

Không dùng gì của gói synvec: tự lượng tử, tự chấm điểm nguyên bằng int64, không chia đoạn.
Ngữ nghĩa:
  - xét các hàng còn sống thoả bộ lọc; điểm 8 bit = tích vô hướng nguyên của mã int8;
  - xếp (điểm 8 bit giảm, id tăng); lấy c đầu (c bắt đầu = max(50, k));
  - chấm lại bằng float64 trên vector float32 đã lưu (cộng tuần tự theo chiều); giữ k hàng (điểm giảm, id tăng);
  - nếu vị trí 8 bit của hàng tệ nhất trong k >= 0,25 * c và còn hàng, gấp đôi c (tối đa max(800, k));
    refine=False: không nới, chỉ dùng c đầu.
"""
import sqlite3
from pathlib import Path

import numpy as np

TARGET, C_MAX, EDGE = 50, 800, 0.25


def quantize(x, scale):
    return np.clip(np.rint(np.asarray(x, np.float32) * np.float32(127.0 / scale)), -127, 127).astype(np.int64)


def exact_scores(vec, q):
    """Điểm chấm lại: cộng float64 tuần tự từ chiều đầu tới chiều cuối (thứ tự cố định nên giống từng bit)."""
    total = np.zeros(len(vec), np.float64)
    for d in range(vec.shape[1]):
        total += vec[:, d].astype(np.float64) * np.float64(q[d])
    return total


class Reference:
    def __init__(self, columns, scale):
        self.columns, self.scale = list(columns), scale
        self.rows = {}                      # id -> (vec float32, cols dict)

    @classmethod
    def from_sqlite(cls, path, columns, scale):
        """Dựng trạng thái từ chính tệp SQLite (nguồn sự thật), không qua chỉ mục."""
        ref = cls(columns, scale)
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            for rid, vec, cols in con.execute("SELECT id, vec, cols FROM rows WHERE deleted = 0"):
                c = np.frombuffer(cols, "<i4")
                if isinstance(vec, int):        # vector nằm ngoài SQLite: số tệp << 44 | vị trí byte
                    (dim,) = con.execute("SELECT value FROM meta WHERE key = 'dim'").fetchone()
                    with open(Path(path).parent / f"vectors_{vec >> 44}.bin", "rb") as f:
                        f.seek(vec & ((1 << 44) - 1))
                        vec = f.read(4 * int(dim.strip('"').split()[0]))
                ref.rows[rid] = (np.frombuffer(vec, "<f4").copy(), dict(zip(columns, c.tolist())))
        finally:
            con.close()
        return ref

    def upsert(self, ids, vecs, cols=None):
        for i, rid in enumerate(ids):
            c = (cols[i] if cols else None) or {}
            self.rows[int(rid)] = (np.asarray(vecs[i], np.float32).copy(),
                                   {n: int(c.get(n, 0)) for n in self.columns})

    def delete(self, ids):
        for rid in ids:
            self.rows.pop(int(rid), None)

    def search(self, q, k=10, flt=None, refine=True):
        q = np.asarray(q, np.float32)
        ids = []
        for rid, (_, c) in self.rows.items():
            ok = True
            for name, rng in (flt or {}).items():
                lo, hi = (rng[0], rng[1]) if isinstance(rng, (list, tuple)) else (rng, rng)
                ok = ok and lo <= c[name] <= hi
            if ok:
                ids.append(rid)
        if not ids or k <= 0:
            return []
        ids = np.array(ids, np.int64)
        vec = np.stack([self.rows[i][0] for i in ids])
        s8 = quantize(vec, self.scale) @ quantize(q, self.scale)
        order = np.lexsort((ids, -s8))
        ids, vec = ids[order], vec[order]
        c, c_max = max(TARGET, k), max(C_MAX if refine else TARGET, k)
        while True:
            m = min(c, len(ids))
            score = exact_scores(vec[:m], q)
            top = np.lexsort((ids[:m], -score))[:k]
            if m < c or c >= c_max or top.max() < EDGE * m:
                break
            c = min(2 * c, c_max)
        return [(int(ids[t]), float(score[t])) for t in top]
