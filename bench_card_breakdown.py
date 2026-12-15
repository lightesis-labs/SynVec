"""Chia nhỏ thời gian card cho một lượt quét chính xác: nhân chấm điểm, chọn ứng viên, chấm lại, và cả đường chính.
Chạy: cd H:\\SynVec; python bench_card_breakdown.py [--rows N]   -> results_card_breakdown.json"""
import argparse
import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synvec_paths  # noqa: E402
from synvec import Database  # noqa: E402
from synvec import kernels as K  # noqa: E402


def med(fn, n=15):
    fn()
    t = []
    for _ in range(n):
        s = clock()
        fn()
        t.append((clock() - s) * 1000)
    return round(float(np.median(t)), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--out", default=str(HERE / "results_card_breakdown.json"))
    a = ap.parse_args()
    base = np.load(synvec_paths.DATA / "base.npy", mmap_mode="r")[:a.rows]
    queries = np.load(synvec_paths.DATA / "queries.npy")[:64].astype(np.float32)
    db = Database(Path(tempfile.mkdtemp(prefix="synvec_bd_")) / "db", gpu=0, snapshot_every_s=0)
    col = db.create("t", "c", base.shape[1], [], normalize=True)
    for lo in range(0, a.rows, 20_000):
        hi = min(lo + 20_000, a.rows)
        col.upsert(list(range(lo, hi)), np.asarray(base[lo:hi], np.float32))
    col.search(queries[0], 10)
    seg = col.segments[0]
    kern = db.kern
    out = {}
    for m in (1, 4, 8, 16):
        qs = queries[:m]
        batch = [col._ask(q[None], 10, None, True)[0] for q in qs] if False else None
        qcodes = np.stack([K.query_code(col._clean_vectors(q[None])[0], col.scale, col.words) for q in qs])
        bounds = [np.zeros((0, 2), np.int32)] * m
        r = {}
        with db.gpu_lock:
            db._bind()
            def score():
                kern.scores(seg.d_codes, seg.d_cols, seg.cap, seg.used, qcodes, bounds, seg.d_scores)
            r["nhân chấm điểm (ms)"] = med(score)
            scan = kern.scores(seg.d_codes, seg.d_cols, seg.cap, seg.used, qcodes, bounds, seg.d_scores)
            wants = np.full(m, 100, np.int32)
            def pick():
                kern.begin()
                kern.queue(0, scan, wants)
                kern.finish()
            r["chọn ứng viên (ms)"] = med(pick)
            q64 = np.stack([col._clean_vectors(q[None])[0].astype(np.float64) for q in qs])
            def pick_exact():
                kern.begin()
                kern.queue(0, scan, wants, seg.d_vec, seg.dim, q64)
                kern.finish()
            r["chọn + chấm lại float64 (ms)"] = med(pick_exact)
        out[m] = r
        print(m, r, flush=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


main()
