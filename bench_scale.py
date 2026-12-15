"""Quy mô lớn: tìm chính xác và tìm gần đúng theo cụm (probe) trên nhiều triệu vector 768 chiều.

Dữ liệu TỔNG HỢP từ Cohere 1 triệu: bản k = base với thứ tự chiều hoán vị ngẫu nhiên riêng (hạt giống cố định), nên mỗi
bản giữ cấu trúc cụm thật của Cohere nhưng các bản xa nhau (tích vô hướng giữa bản khác nhau ~ ngẫu nhiên). Câu hỏi
lấy từ queries.npy, mỗi câu thuộc một bản (cùng hoán vị). Không phải phân bố thật của một kho 8 triệu: chỉ để thấy
chi phí quét, gom cụm và độ đúng khi số hàng tăng.
Độ trùng = tỉ lệ 10 kết quả đầu trùng với tìm chính xác của chính SynVec (không probe), 64 câu.

Chạy: cd H:\\SynVec; python bench_scale.py [--copies 8] [--seconds 3] [--tmp H:/SynVec-work/tmp]  -> results_scale.json
"""
import argparse
import json
import platform
import shutil
import sys
import tempfile
from pathlib import Path
from time import perf_counter as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synvec_paths  # noqa: E402
from synvec import Database  # noqa: E402
from bench_concurrency import run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copies", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--groups", default="8,16,32")
    ap.add_argument("--probes", default="1,2,4")
    ap.add_argument("--threads", default="1,16")
    ap.add_argument("--tmp", default=None)
    ap.add_argument("--out", default=str(HERE / "results_scale.json"))
    a = ap.parse_args()
    base = np.load(synvec_paths.DATA / "base.npy", mmap_mode="r")
    n1, dim = base.shape
    n = n1 * a.copies
    rng = np.random.default_rng(2026)
    perms = [np.arange(dim)] + [rng.permutation(dim) for _ in range(a.copies - 1)]
    q0 = np.load(synvec_paths.DATA / "queries.npy")[:64].astype(np.float32)
    queries = np.stack([q[perms[i % a.copies]] for i, q in enumerate(q0)])
    tmp = Path(tempfile.mkdtemp(prefix="synvec_scale_", dir=a.tmp))
    out, info = [], dict(rows=n, dim=dim, copies=a.copies, platform=platform.platform())
    try:
        db = Database(tmp / "db", gpu=0, snapshot_every_s=0)
        col = db.create("t", "c", dim, [], normalize=True)
        t0 = clock()
        for k in range(a.copies):
            for lo in range(0, n1, 20_000):
                hi = min(lo + 20_000, n1)
                col.upsert(list(range(k * n1 + lo, k * n1 + hi)), np.asarray(base[lo:hi], np.float32)[:, perms[k]])
            print(f"nạp bản {k + 1}/{a.copies}: {clock() - t0:.0f} s", flush=True)
        info["load_s"] = round(clock() - t0, 1)
        t0 = clock()
        col.snapshot()
        info["snapshot_s"] = round(clock() - t0, 1)
        info["segments"] = len(col.segments)
        info["disk_bytes"] = sum(f.stat().st_size for f in (tmp / "db").rglob("*") if f.is_file())
        col.search(queries[0], 10)
        truth = [[h["id"] for h in col.search(q, 10)] for q in queries]
        threads = [int(x) for x in a.threads.split(",")]

        def measure(label, fn, **extra):
            ids = [[h["id"] for h in fn(q)] for q in queries]
            rec = float(np.mean([len(set(x) & set(t)) / 10 for x, t in zip(ids, truth)]))
            row = dict(label=label, recall=round(rec, 3), segments=len(col.segments), **extra)
            for th in threads:
                r = run(col, fn, queries, th, a.seconds)
                row[f"qps_{th}"], row[f"p50_ms_{th}"] = r["qps"], r["p50_ms"]
            print(row, flush=True)
            out.append(row)

        measure("chính xác, chưa gom cụm", lambda q: col.search(q, 10))
        for g in [int(x) for x in a.groups.split(",")]:
            t0 = clock()
            col.build_clusters(None, g)
            s = round(clock() - t0, 1)
            measure(f"groups={g} chính xác", lambda q: col.search(q, 10), cluster_s=s)
            for p in [int(x) for x in a.probes.split(",")]:
                measure(f"groups={g} probe={p}", lambda q, p=p: col.search(q, 10, probe=p), probe=p)
            Path(a.out).write_text(json.dumps(dict(info=info, results=out), ensure_ascii=False, indent=1), encoding="utf-8")
        Path(a.out).write_text(json.dumps(dict(info=info, results=out), ensure_ascii=False, indent=1), encoding="utf-8")
        db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
