"""Đo SynVec khi nhiều người hỏi cùng lúc trên 1 triệu vector 768 chiều: câu/giây theo số luồng, cỡ lượt gộp trung bình,
thời gian card và thời gian chốt kết quả trên CPU, và mức dùng CPU của tiến trình.

Chạy: cd H:\\SynVec; python bench_concurrency.py [--rows N] [--seconds 4]   -> results_concurrency.json
"""
import argparse
import json
import platform
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from time import perf_counter as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synvec_paths  # noqa: E402
from synvec import Database  # noqa: E402

THREADS = (1, 2, 4, 8, 16, 32)


def run(col, fn, queries, threads, seconds):
    done, lat = [0] * threads, [[] for _ in range(threads)]
    stop = time.monotonic() + seconds

    def work(i):
        j = i
        while time.monotonic() < stop:
            t = clock()
            fn(queries[j % len(queries)])
            lat[i].append(clock() - t)
            j += threads
            done[i] += 1

    c = col.combiner
    j0, b0, cpu0, t0 = c.jobs, c.batches, time.process_time(), clock()
    ts = [threading.Thread(target=work, args=(i,)) for i in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    wall = clock() - t0
    allv = np.concatenate([np.array(x) for x in lat]) * 1000
    jobs, batches = c.jobs - j0, c.batches - b0
    return dict(qps=round(sum(done) / wall, 1), p50_ms=round(float(np.percentile(allv, 50)), 2),
                p95_ms=round(float(np.percentile(allv, 95)), 2),
                mean_batch=round(jobs / max(batches, 1), 2),
                cpu_cores=round((time.process_time() - cpu0) / wall, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--max-batch", type=int, default=None)
    ap.add_argument("--exact-only", action="store_true")
    ap.add_argument("--out", default=str(HERE / "results_concurrency.json"))
    a = ap.parse_args()
    n = a.rows
    rng = np.random.default_rng(2026)
    base = np.load(synvec_paths.DATA / "base.npy", mmap_mode="r")[:n]
    queries = np.load(synvec_paths.DATA / "queries.npy")[:64].astype(np.float32)
    tmp = Path(tempfile.mkdtemp(prefix="synvec_conc_"))
    extra = {} if a.max_batch is None else dict(max_batch=a.max_batch)
    db = Database(tmp / "db", gpu=0, snapshot_every_s=0, **extra)
    try:
        col = db.create("t", "c", base.shape[1], ["g"], normalize=True)
        g = rng.integers(0, 10, n)
        for lo in range(0, n, 20_000):
            hi = min(n, lo + 20_000)
            col.upsert(list(range(lo, hi)), np.asarray(base[lo:hi], np.float32),
                       [{"g": int(g[i])} for i in range(lo, hi)])
        col.search(queries[0], 10)
        out = {}

        def phase(cases):
            for name, fn in cases.items():
                out[name] = {}
                for th in THREADS:
                    r = run(col, fn, queries, th, a.seconds)
                    out[name][str(th)] = r
                    print(f"{name:24s} {th:3d} luồng: {r}", flush=True)

        def state():
            print("trên card (vector, mã 8 bit):", [(s.d_vec is not None, s.d_codes is not None) for s in col.segments][:4],
                  "số đoạn", len(col.segments), flush=True)

        state()
        phase({
            "chính xác": lambda q: col.search(q, 10),
            "chính xác + lọc g=3": lambda q: col.search(q, 10, {"g": 3}),
            "1 bit coarse=500": lambda q: col.search(q, 10, coarse=500),
        })
        if a.exact_only:
            Path(a.out).write_text(json.dumps(dict(rows=n, max_batch=db.max_batch, cases=out), ensure_ascii=False, indent=1), encoding="utf-8")
            return
        t0 = clock()
        col.build_clusters()
        cluster_s = round(clock() - t0, 1)
        col.search(queries[0], 10)
        state()
        cases = {
            "cụm probe=8": lambda q: col.search(q, 10, probe=8),
            "cụm probe=8 + 1 bit": lambda q: col.search(q, 10, coarse=500, probe=8),
        }
        phase(cases)
        res = dict(rows=n, dim=int(base.shape[1]), cluster_s=cluster_s, max_batch=db.max_batch, cases=out,
                   machine=platform.platform())
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    finally:
        db.close()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
