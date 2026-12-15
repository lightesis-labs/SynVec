"""Đo tốc độ và độ đúng khi vector dài hơn 768 chiều (1536, 3072...).

Chạy: python bench_dims.py --root <thư mục tạm> --dim 1536 --rows 1000000 [--queries 32]
Dữ liệu là số giả: các cụm Gauss chuẩn hoá (hạt giống 2026), câu hỏi = hàng có sẵn cộng nhiễu. Tốc độ quét không
phụ thuộc nội dung, nhưng độ đúng (recall) chỉ mang tính tham khảo so với dữ liệu thật. Đáp án đối chiếu: tích
vô hướng float32 trên CPU của toàn bộ hàng. Kết quả in ra JSON.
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


def make_data(rows, dim, queries, seed=2026):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((256, dim)).astype(np.float32)
    base = np.empty((rows, dim), np.float32)
    for lo in range(0, rows, 50_000):
        hi = min(rows, lo + 50_000)
        pick = rng.integers(0, len(centers), hi - lo)
        block = centers[pick] + 0.7 * rng.standard_normal((hi - lo, dim)).astype(np.float32)
        base[lo:hi] = block / np.linalg.norm(block, axis=1, keepdims=True)
    src = rng.integers(0, rows, queries)
    q = base[src] + 0.05 * rng.standard_normal((queries, dim)).astype(np.float32) / np.sqrt(dim)
    return base, q / np.linalg.norm(q, axis=1, keepdims=True)


def exact_top(base, queries, k):
    best = np.empty((len(queries), k), np.int64)
    scores = np.empty((len(queries), len(base)), np.float32)
    for lo in range(0, len(base), 100_000):
        scores[:, lo:lo + 100_000] = queries @ base[lo:lo + 100_000].T
    for i in range(len(queries)):
        part = np.argpartition(-scores[i], k)[:k]
        best[i] = part[np.argsort(-scores[i][part], kind="stable")]
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--dim", type=int, required=True)
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--queries", type=int, default=32)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    base, queries = make_data(args.rows, args.dim, args.queries)
    truth = exact_top(base, queries, args.k)
    db = Database(args.root, snapshot_every_s=0)
    try:
        col = db.create("bench", f"d{args.dim}", args.dim, normalize=False)
        t = clock()
        for lo in range(0, args.rows, 10_000):
            hi = min(args.rows, lo + 10_000)
            col.upsert(range(lo, hi), base[lo:hi])
        load_s = clock() - t
        for q in queries[:4]:
            col.search(q, args.k)
        ts, hit = [], 0
        for q, want in zip(queries, truth):
            t = clock()
            out = col.search(q, args.k)
            ts.append(clock() - t)
            hit += len({h["id"] for h in out} & set(want.tolist()))
        batches = [queries[i:i + 8] for i in range(0, len(queries) - 7, 8)]
        col.search_many(batches[0], args.k)
        tb = []
        for b in batches:
            t = clock()
            col.search_many(b, args.k)
            tb.append(clock() - t)
        on_card = [s.d_codes is not None for s in col.segments], [s.d_vec is not None for s in col.segments]
        print(json.dumps(dict(
            dim=args.dim, rows=args.rows, gpu=db.gpu.name if db.gpu else None,
            load_rows_per_s=round(args.rows / load_s), search_p50_ms=round(1000 * float(np.median(ts)), 2),
            batch8_p50_ms=round(1000 * float(np.median(tb)), 2), batch8_per_query_ms=round(1000 * float(np.median(tb)) / 8, 2),
            recall_at_k=round(hit / (args.queries * args.k), 4),
            codes_on_card=on_card[0], float_vectors_on_card=on_card[1],
            codes_gb=round(args.rows * args.dim / 2 ** 30, 2)), ensure_ascii=False))
    finally:
        db.close()


if __name__ == "__main__":
    main()
