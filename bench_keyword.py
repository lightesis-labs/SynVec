"""Đo tìm từ khoá và tìm lai, và chi phí của chỉ mục chữ khi ghi.

Chạy: python bench_keyword.py --root <thư mục tạm> [--rows 200000] [--dim 128]   (kết quả in ra JSON)
Văn bản giả: mỗi hàng 24 từ lấy từ bộ 50.000 từ theo phân bố Zipf (hạt giống 2026), nên có từ rất hiếm lẫn từ gặp ở
phần lớn hàng. Ghi: cùng một lô vector, một lần không kèm văn bản, một lần kèm văn bản.
"""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synvec_paths  # noqa: E402,F401
from synvec import Database  # noqa: E402

WORDS, LENGTH = 50_000, 24


def documents(rng, n):
    ranks = np.minimum(rng.zipf(1.3, (n, LENGTH)), WORDS)
    return [" ".join(f"w{r}" for r in row) for row in ranks]


def timed(fn, items):
    ts = []
    for x in items:
        t = clock()
        fn(x)
        ts.append(clock() - t)
    return round(1000 * float(np.median(ts)), 3), round(1000 * float(np.percentile(ts, 95)), 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--dim", type=int, default=128)
    args = ap.parse_args()
    rng = np.random.default_rng(2026)
    vecs = rng.standard_normal((args.rows, args.dim)).astype(np.float32)
    texts = documents(rng, args.rows)
    db = Database(args.root, snapshot_every_s=0)
    try:
        plain = db.create("bench", "plain", args.dim, columns=["a"])
        full = db.create("bench", "full", args.dim, columns=["a"])
        res = dict(rows=args.rows, dim=args.dim, gpu=db.gpu.name if db.gpu else None)
        for key, col, with_text in (("load_plain_rows_per_s", plain, False), ("load_text_rows_per_s", full, True)):
            t = clock()
            for lo in range(0, args.rows, 10_000):
                hi = min(args.rows, lo + 10_000)
                col.upsert(range(lo, hi), vecs[lo:hi], [{"a": i % 100} for i in range(lo, hi)],
                           texts[lo:hi] if with_text else None)
            res[key] = round(args.rows / (clock() - t))
        small = [int(i) for i in rng.integers(0, args.rows - 1, 40)]
        for key, col, with_text in (("write1_plain_ms", plain, False), ("write1_text_ms", full, True)):
            res[key] = timed(lambda i: col.upsert([i], vecs[i:i + 1], [{"a": i % 100}], [texts[i]] if with_text else None),
                             small)
        rare = [f"w{int(r)}" for r in rng.integers(2000, WORDS, 40)]
        common = ["w1", "w2", "w3"]
        res["search_rare_word_ms"] = timed(lambda w: full.keyword_search(w, 10), rare)
        res["search_common_word_ms"] = timed(lambda _: full.keyword_search("w1", 10), range(20))
        res["search_three_common_any_ms"] = timed(lambda _: full.keyword_search(" ".join(common), 10), range(20))
        res["search_three_common_all_ms"] = timed(lambda _: full.keyword_search(" ".join(common), 10, mode="all"), range(20))
        res["search_rare_filtered_ms"] = timed(lambda w: full.keyword_search(w, 10, {"a": [0, 4]}), rare)
        for i in small[:10]:                                   # card nghỉ lâu thì chạy chậm lúc đầu: làm nóng trước
            full.search(vecs[i], 10)
        res["vector_only_ms"] = timed(lambda i: full.search(vecs[i], 10), small)
        res["hybrid_ms"] = timed(lambda i: full.hybrid_search(vecs[i], rare[i % len(rare)], 10), small)
        print(json.dumps(res, ensure_ascii=False, indent=1))
    finally:
        db.close()


if __name__ == "__main__":
    main()
