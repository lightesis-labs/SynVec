"""Đo lợi ích của chia nhóm theo miền (partition_by) khi dữ liệu lớn hơn card.

Chạy: python bench_partition.py --root <thư mục tạm> [--rows 1000000] [--dim 768] [--domains 16] [--budget-mb 400]
Dữ liệu giả: mỗi hàng thuộc một miền (cột "dom"), vector là cụm Gauss chuẩn hoá (hạt giống 2026). Câu hỏi luôn lọc
theo một miền, lệch: 80% vào 2 miền nóng, 20% đều các miền còn lại. Mỗi cấu hình (không chia nhóm / chia nhóm) chạy
với hạn mức card nhỏ (không chứa hết) và lớn (chứa hết). Kiểm tra kết quả hai bộ sưu tập giống hệt nhau từng bit.
Số đo: trung vị và p95 mỗi câu (ms), số đoạn bị bỏ qua, số lần đổi chỗ, đoạn nằm trên card. In JSON.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path
from time import perf_counter as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synvec_paths  # noqa: E402,F401
from synvec import Database  # noqa: E402


def make(rows, dim, domains, seed=2026):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((64, dim)).astype(np.float32)
    dom = rng.integers(0, domains, rows)                 # miền xen kẽ ngẫu nhiên khi ghi (như dữ liệu thật)
    base = np.empty((rows, dim), np.float32)
    for lo in range(0, rows, 50_000):
        hi = min(rows, lo + 50_000)
        block = centers[rng.integers(0, 64, hi - lo)] + 0.7 * rng.standard_normal((hi - lo, dim)).astype(np.float32)
        base[lo:hi] = block / np.linalg.norm(block, axis=1, keepdims=True)
    return base, dom, rng


def run(root, base, dom, queries, qdom, partition, budget, domains):
    shutil.rmtree(root, ignore_errors=True)
    db = Database(root, snapshot_every_s=0, gpu_budget_bytes=int(budget * 2 ** 20))
    try:
        col = db.create("b", "kb", base.shape[1], ["dom"], partition_by="dom" if partition else None)
        t = clock()
        for lo in range(0, len(base), 10_000):
            hi = min(len(base), lo + 10_000)
            col.upsert(range(lo, hi), base[lo:hi], [{"dom": int(d)} for d in dom[lo:hi]])
        load_s = clock() - t
        for q, d in zip(queries[:8], qdom[:8]):                       # khởi động card và để đoạn nóng đổi chỗ
            col.search(q, 10, {"dom": int(d)})
        for q, d in zip(queries, qdom):
            col.search(q, 10, {"dom": int(d)})
        ts, hits = [], []
        before = col.info()
        for q, d in zip(queries, qdom):
            t = clock()
            out = col.search(q, 10, {"dom": int(d)})
            ts.append((clock() - t) * 1e3)
            hits.append([(h["id"], h["score"]) for h in out])
        info = col.info()
        return dict(partition=partition, budget_mb=budget, load_rows_per_s=round(len(base) / load_s),
                    p50_ms=round(float(np.median(ts)), 2), p95_ms=round(float(np.percentile(ts, 95)), 2),
                    segments=info["segments"], resident_segments=info["resident_segments"], swaps=info["swaps"],
                    skipped_per_query=round((info["skipped_scans"] - before["skipped_scans"]) / len(queries), 2)), hits
    finally:
        db.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--domains", type=int, default=16)
    ap.add_argument("--budget-mb", type=float, default=400)
    ap.add_argument("--big-budget-mb", type=float, default=6000)
    ap.add_argument("--queries", type=int, default=200)
    a = ap.parse_args()
    base, dom, rng = make(a.rows, a.dim, a.domains)
    src = rng.integers(0, a.rows, a.queries)
    queries = base[src] + 0.05 * rng.standard_normal((a.queries, a.dim)).astype(np.float32) / np.sqrt(a.dim)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    hot = rng.random(a.queries) < 0.8
    qdom = np.where(hot, rng.integers(0, 2, a.queries), rng.integers(2, a.domains, a.queries))
    out = []
    for budget in (a.budget_mb, a.big_budget_mb):
        results = {}
        for partition in (False, True):
            row, hits = run(Path(a.root) / f"{'p' if partition else 'n'}{int(budget)}", base, dom, queries, qdom,
                            partition, budget, a.domains)
            results[partition] = hits
            out.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        same = results[False] == results[True]
        print("kết quả hai cách giống hệt từng bit:", same, flush=True)
        out[-1]["same_as_unpartitioned"] = same
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
