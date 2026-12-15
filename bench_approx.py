"""Đo đoạn mã máy quét trên CPU và hai cách tìm gần đúng (coarse, probe) trên vector thật.

Chạy: python bench_approx.py --root <thư mục tạm> [--rows 1000000] [--queries 100] [--small-budget-mb 300] [--groups N]
Dữ liệu: base.npy / queries.npy của Cohere 768 chiều (synvec_paths.DATA), chuẩn hoá độ dài. Đáp án đối chiếu: tích vô
hướng float32 của mọi hàng. Mỗi cấu hình hỏi từng câu một (sau lượt khởi động), đo trung vị, p95 (ms) và recall@10.
Các chế độ: card (đủ chỗ), card chỉ còn --small-budget-mb, CPU mã máy, CPU NumPy. Mọi chế độ phải trả kết quả giống
hệt từng bit ở cùng cấu hình; script tự kiểm và in "identical". Không có card thì chỉ chạy hai chế độ CPU.
Số thô in ra JSON và ghi vào --out.
"""
import argparse
import ctypes
import json
import os
import shutil
import sys
from pathlib import Path
from time import perf_counter as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synvec_paths  # noqa: E402,F401
from synvec import Database, native  # noqa: E402
from synvec.server import auto_gpu  # noqa: E402

K = 10
EXACT = ("exact", {})
FLAT = [EXACT] + [(f"coarse={n}", dict(coarse=n)) for n in (100, 500, 2000)]
CLUSTERED = [EXACT] + [(f"probe={p}", dict(probe=p)) for p in (4, 16, 64)] + [("probe=16 coarse=500",
                                                                               dict(probe=16, coarse=500))]


def full_speed():
    """Windows dồn tiến trình nền đang tải sang nhân tiết kiệm điện: xin chạy đủ tốc độ, nếu không số đo sai."""
    if os.name != "nt":
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    state = (ctypes.c_ulong * 3)(1, 1, 0)        # phiên bản, điều khiển tốc độ thực thi, tắt bóp
    if not kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), 4, state, ctypes.sizeof(state)):
        raise ctypes.WinError(ctypes.get_last_error())


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def exact_top(base, queries):
    ids = np.empty((len(queries), 0), np.int64)
    scores = np.empty((len(queries), 0), np.float32)
    for lo in range(0, len(base), 100_000):
        block = queries @ unit(np.asarray(base[lo:lo + 100_000], np.float32)).T
        ids = np.hstack((ids, np.broadcast_to(np.arange(lo, lo + block.shape[1]), block.shape)))
        scores = np.hstack((scores, block))
        keep = np.argpartition(-scores, K, axis=1)[:, :K]
        ids, scores = np.take_along_axis(ids, keep, 1), np.take_along_axis(scores, keep, 1)
    return [set(row.tolist()) for row in ids]


def measure(col, queries, truth, options, warm):
    for q in queries[:warm]:
        col.search(q, K, **options)
    times, hits = [], []
    for q in queries:
        t = clock()
        out = col.search(q, K, **options)
        times.append((clock() - t) * 1e3)
        hits.append([(h["id"], h["score"]) for h in out])
    recall = np.mean([len(truth[i] & {h[0] for h in hits[i]}) / K for i in range(len(queries))])
    return dict(p50_ms=round(float(np.median(times)), 2), p95_ms=round(float(np.percentile(times, 95)), 2),
                recall=round(float(recall), 4)), hits


def run_modes(root, modes, configs, queries, truth, seen, out, phase):
    for mode, gpu, budget, use_native in modes:
        native._lib = False if use_native else None
        db = Database(root, gpu=gpu, gpu_budget_bytes=budget, snapshot_every_s=0)
        try:
            col = db.get("bench", "kb")
            count = len(queries) if gpu is not None else min(len(queries), 30)     # CPU NumPy rất chậm
            for name, options in configs:
                row, hits = measure(col, queries[:count], truth[:count], options, warm=4)
                first = seen.setdefault((phase, name), hits)
                n = min(len(first), len(hits))
                info = col.info()
                row = dict(phase=phase, mode=mode, config=name, queries=count, identical=first[:n] == hits[:n],
                           resident=info["resident_segments"], resident_bits=info["resident_bit_segments"],
                           segments=info["segments"], **row)
                out.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
        finally:
            db.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--small-budget-mb", type=int, default=300)
    ap.add_argument("--groups", type=int, default=None, help="gộp các cụm thành ngần này đoạn")
    ap.add_argument("--out", default=str(HERE / "results_approx.json"))
    a = ap.parse_args()
    full_speed()
    if native.load() is None:
        sys.exit("chưa dựng đoạn mã máy: python -m synvec build-native")
    base = np.load(synvec_paths.DATA / "base.npy", mmap_mode="r")[:a.rows]
    queries = unit(np.load(synvec_paths.DATA / "queries.npy")[:a.queries].astype(np.float32))
    truth = exact_top(base, queries)
    gpu = auto_gpu()
    modes = [] if gpu is None else [("card", gpu, None, True),
                                    ("card-small", gpu, a.small_budget_mb << 20, True)]
    modes += [("cpu-native", None, None, True), ("cpu-numpy", None, None, False)]

    shutil.rmtree(a.root, ignore_errors=True)
    out, seen, build = [], {}, {}
    db = Database(a.root, snapshot_every_s=0)
    try:
        col = db.create("bench", "kb", base.shape[1], normalize=True)
        t = clock()
        for lo in range(0, len(base), 10_000):
            col.upsert(range(lo, min(len(base), lo + 10_000)), np.asarray(base[lo:lo + 10_000]))
        build["load_s"] = round(clock() - t, 1)
        t = clock()
        col.search(queries[0], K, coarse=100)          # lượt đầu dựng chỉ mục 1 bit
        build["first_coarse_s"] = round(clock() - t, 2)
    finally:
        db.close()
    run_modes(a.root, modes, FLAT, queries, truth, seen, out, "flat")
    native._lib = False
    db = Database(a.root, gpu=gpu, snapshot_every_s=0)
    try:
        t = clock()
        build["clusters"] = db.get("bench", "kb").build_clusters(groups=a.groups)["clusters"]
        build["cluster_s"] = round(clock() - t, 1)
    finally:
        db.close()
    run_modes(a.root, modes, CLUSTERED, queries, truth, seen, out, "clustered")
    exact_same = seen[("flat", "exact")] == seen[("clustered", "exact")]
    result = dict(rows=a.rows, groups=a.groups, dim=int(base.shape[1]), cores=os.cpu_count(), small_budget_mb=a.small_budget_mb,
                  build=build, exact_unchanged_by_clustering=exact_same,
                  all_identical=all(r["identical"] for r in out), runs=out)
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
