"""Đo lợi ích của việc đọc song song vector float32 khi chấm lại từ ổ (card chỉ giữ chỉ mục 8 bit).

Chạy: python bench_prefetch.py --root <thư mục tạm> [--rows 1000000] [--dim 3072] [--budget-gb 3.4]
Nạp dữ liệu giả nếu thư mục chưa có (dùng lại lần sau). Hạn mức card đặt vừa đủ chứa chỉ mục 8 bit, không chứa
float32, nên mọi lần chấm lại đều đọc từ tệp. Xen kẽ tắt/bật 3 lượt, mỗi lượt 40 câu hỏi vào hàng ngẫu nhiên;
in trung vị (ms) và kiểm tra kết quả giống hệt khi tắt. Chú ý: bộ nhớ đệm của hệ điều hành làm số đo phụ thuộc RAM.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synvec_paths  # noqa: E402,F401
from synvec import Database  # noqa: E402
from synvec import collection as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--dim", type=int, default=3072)
    ap.add_argument("--budget-gb", type=float, default=3.4)
    a = ap.parse_args()
    db = Database(a.root, snapshot_every_s=0, gpu_budget_bytes=int(a.budget_gb * 2 ** 30))
    try:
        try:
            col = db.get("b", "kb")
        except Exception:
            col = db.create("b", "kb", a.dim, normalize=False)
            rng = np.random.default_rng(1)
            centers = rng.standard_normal((64, a.dim)).astype(np.float32)
            for lo in range(0, a.rows, 10000):
                hi = min(a.rows, lo + 10000)
                v = centers[rng.integers(0, 64, hi - lo)] + 0.7 * rng.standard_normal((hi - lo, a.dim)).astype(np.float32)
                col.upsert(range(lo, hi), v / np.linalg.norm(v, axis=1, keepdims=True))
        print("đoạn (chỉ mục trên card, float32 trên card):", [(s.d_codes is not None, s.d_vec is not None) for s in col.segments])
        rng = np.random.default_rng(7)

        def run(on, n=40):
            C.PREFETCH_ROWS = 16 if on else 0
            ts = []
            for _ in range(n):
                s = col.segments[int(rng.integers(0, len(col.segments)))]
                q = np.array(s.vec[int(rng.integers(0, s.used))])
                q += rng.standard_normal(len(q)).astype(np.float32) * 0.01
                t = time.perf_counter()
                col.search(q, 10)
                ts.append(time.perf_counter() - t)
            return float(np.median(ts) * 1e3)

        for _ in range(3):
            print(f"tắt {run(False):.2f} ms   bật {run(True):.2f} ms")
        q = np.array(col.segments[0].vec[5])
        C.PREFETCH_ROWS = 0
        off = col.search(q, 10)
        C.PREFETCH_ROWS = 16
        print("kết quả giống hệt:", off == col.search(q, 10))
    finally:
        db.close()


if __name__ == "__main__":
    main()
