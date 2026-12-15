"""Tìm gần đúng theo cụm: số đoạn (groups) và probe ảnh hưởng thế nào tới câu/giây và độ trùng với kết quả chính xác.

Chạy: cd H:\\SynVec; python bench_probe.py [--rows 1000000] [--seconds 3]   -> results_probe.json
Độ trùng = tỉ lệ 10 kết quả đầu trùng với tìm chính xác (không probe), trung bình trên 64 câu.
"""
import argparse
import json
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
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--groups", default="0,64,32,16,8")
    ap.add_argument("--probes", default="1,2,4,8")
    ap.add_argument("--threads", default="1,16")
    a = ap.parse_args()
    n = a.rows
    base = np.load(synvec_paths.DATA / "base.npy", mmap_mode="r")[:n]
    queries = np.load(synvec_paths.DATA / "queries.npy")[:64].astype(np.float32)
    tmp = Path(tempfile.mkdtemp(prefix="synvec_probe_"))
    try:
        db = Database(tmp / "db", gpu=0, snapshot_every_s=0)
        col = db.create("t", "c", base.shape[1], [], normalize=True)
        for lo in range(0, n, 20_000):
            hi = min(lo + 20_000, n)
            col.upsert(list(range(lo, hi)), np.asarray(base[lo:hi], np.float32))
        col.search(queries[0], 10)
        truth = [[h["id"] for h in col.search(q, 10)] for q in queries]
        threads = [int(x) for x in a.threads.split(",")]
        out = []

        def measure(label, fn, **info):
            ids = [[h["id"] for h in fn(q)] for q in queries]
            recall = float(np.mean([len(set(x) & set(t)) / 10 for x, t in zip(ids, truth)]))
            row = dict(label=label, recall=round(recall, 3), segments=len(col.segments), **info)
            for th in threads:
                row[f"qps_{th}"] = run(col, fn, queries, th, a.seconds)["qps"]
            print(row, flush=True)
            out.append(row)

        measure("chính xác, chưa gom cụm", lambda q: col.search(q, 10))
        for g in [int(x) for x in a.groups.split(",")]:
            t0 = clock()
            col.build_clusters(None, g or None)
            s = round(clock() - t0, 1)
            measure(f"gom cụm groups={g or 'mỗi cụm một đoạn'}, chính xác", lambda q: col.search(q, 10), cluster_s=s)
            for p in [int(x) for x in a.probes.split(",")]:
                measure(f"groups={g or 'mặc định'} probe={p}", lambda q, p=p: col.search(q, 10, probe=p), probe=p)
        (HERE / "results_probe.json").write_text(json.dumps(dict(rows=n, results=out), ensure_ascii=False, indent=1),
                                                 encoding="utf-8")
        db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
