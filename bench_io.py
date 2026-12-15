"""Đo đường đi card <-> máy của một câu tìm và một lần ghi: thời gian, số lần chờ card, số byte chép qua lại.

Chạy: python bench_io.py --root <thư mục tạm> [--rows 1000000] [--label ten]   (kết quả in ra dạng JSON)
Dữ liệu: Cohere 768 chiều ở SynBit/experiments/quant_1m/data/cohere. Thư mục tạm dùng lại được giữa các lần đo.
Trường "hits_sha" là băm của mọi kết quả (id + điểm đúng từng bit): hai lần đo phải giống nhau.
"""
import argparse
import hashlib
import json
import struct
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synvec_paths  # noqa: E402
from synvec import Database  # noqa: E402
from synbit import cuda  # noqa: E402

IO, TIME = Counter(), Counter()


def count(cls, name, kind, size):
    old = getattr(cls, name)

    def new(*a, **kw):
        t = clock()
        out = old(*a, **kw)
        TIME[kind] += clock() - t
        IO[kind] += 1
        IO[kind + "_bytes"] += size(a, out)
        return out
    setattr(cls, name, new)


count(cuda.Buffer, "upload", "up", lambda a, out: np.asarray(a[1]).nbytes)
count(cuda.Buffer, "upload_in_order", "up", lambda a, out: np.asarray(a[1]).nbytes)
count(cuda.Buffer, "download", "down", lambda a, out: out.nbytes)
count(cuda.Gpu, "sync", "wait", lambda a, out: 0)


def measure(fn, items, warm=4):
    for x in items[:warm]:
        fn(x)
    IO.clear(), TIME.clear()
    ts, out = [], []
    for x in items:
        t = clock()
        out.append(fn(x))
        ts.append(clock() - t)
    n = len(items)
    row = dict(p50_ms=round(1000 * float(np.median(ts)), 3), mean_ms=round(1000 * float(np.mean(ts)), 3),
               waits=IO["wait"] / n, uploads=IO["up"] / n, downloads=IO["down"] / n,
               up_kb=round(IO["up_bytes"] / n / 1024, 1), down_kb=round(IO["down_bytes"] / n / 1024, 1),
               wait_ms=round(1000 * TIME["wait"] / n, 3), copy_ms=round(1000 * (TIME["up"] + TIME["down"]) / n, 3))
    return row, out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    base = np.load(synvec_paths.DATA / "base.npy", mmap_mode="r")[:args.rows]
    queries = np.load(synvec_paths.DATA / "queries.npy")[:64]
    db = Database(args.root, snapshot_every_s=0)
    try:
        name = f"io{args.rows}"
        if "bench" not in {t for t, _ in db.cols} or name not in db.list("bench"):
            col = db.create("bench", name, base.shape[1], columns=["a"])
            a = np.random.default_rng(7).integers(0, 100, len(base))
            for lo in range(0, len(base), 10_000):
                hi = min(len(base), lo + 10_000)
                col.upsert(range(lo, hi), base[lo:hi], [{"a": int(v)} for v in a[lo:hi]])
                print(f"  nạp {hi}", file=sys.stderr, flush=True)
            col.snapshot()
        col = db.get("bench", name)
        col._rerank = timed(col._rerank, "rerank")
        res = dict(label=args.label, rows=col.info()["rows"], gpu=db.gpu.name if db.gpu else None)
        sha = hashlib.sha256()

        def digest(hits):
            for h in hits:
                sha.update(struct.pack("<qd", h["id"], h["score"]))

        for key, flt in (("one", None), ("one_filter", {"a": [0, 9]})):
            row, out = measure(lambda q: col.search(q, 10, flt), list(queries))
            row["rerank_ms"] = round(1000 * TIME["rerank"] / len(queries), 3)
            res[key] = row
            for hits in out:
                digest(hits)
        batches = [queries[i:i + 8] for i in range(0, 64, 8)]
        row, out = measure(lambda qs: col.search_many(qs, 10), batches, warm=1)
        row["rerank_ms"] = round(1000 * TIME["rerank"] / len(batches), 3)
        res["batch8"] = row
        for many in out:
            for hits in many:
                digest(hits)
        res["hits_sha"] = sha.hexdigest()[:16]
        # ghi đè hàng đã có (dữ liệu y nguyên, nên kết quả tìm không đổi giữa hai lần đo)
        rng = np.random.default_rng(8)
        for key, size in (("write1", 1), ("write100", 100)):
            starts = [int(x) for x in rng.integers(0, len(base) - size, 20)]
            a = np.random.default_rng(7).integers(0, 100, len(base))
            row, _ = measure(lambda s: col.upsert(range(s, s + size), base[s:s + size],
                                                  [{"a": int(v)} for v in a[s:s + size]]), starts, warm=2)
            res[key] = row
        print(json.dumps(res, ensure_ascii=False, indent=1))
    finally:
        db.close()


def timed(fn, key):
    def new(*a):
        t = clock()
        out = fn(*a)
        TIME[key] += clock() - t
        return out
    return new


if __name__ == "__main__":
    main()
