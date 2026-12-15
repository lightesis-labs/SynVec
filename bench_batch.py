"""Gộp câu rộng tới đâu thì còn lợi: thời gian theo số câu một lượt, và A/B trần lượt 8 với 16.

python bench_batch.py <thư mục CSDL> -> results_batch_width.json
Thư mục CSDL là thư mục do bench_agents.py --root tạo ra (bộ "b/c", 1 triệu vector).
"""
import json
import sys
import threading
import time
from pathlib import Path
from statistics import median

import numpy as np

import synvec_paths
from redis_bench import PLANS
from synvec import Database, kernels as K

K.WIDTHS = (1, 2, 4, 8, 16, 32)  # chỉ để đo: gói phát hành dừng ở 16
OUT = Path(__file__).with_name("results_batch_width.json")


def widths(root, q, gpu):
    """Một người gọi search_many(m câu): thời gian trọn lượt và phần chờ card."""
    options = {} if gpu else {"gpu": None}
    db = Database(root, snapshot_every_s=0, max_batch=32, **options)
    col = db.get("b", "c")
    rows, waited, finish = [], [0.0], K.GpuKernels.finish

    def timed(self):
        t = time.perf_counter()
        finish(self)
        waited[0] += time.perf_counter() - t

    K.GpuKernels.finish = timed
    for m in (1, 8, 16, 32) if gpu else (1, 8, 16):
        for _ in range(20 if gpu else 1):
            col.search_many(q[:m], 10)
        ts, waited[0] = [], 0.0
        for _ in range(60 if gpu else 8):
            t = time.perf_counter()
            col.search_many(q[:m], 10)
            ts.append(time.perf_counter() - t)
        rows.append({"gpu": gpu, "queries": m, "total_p50_ms": median(ts) * 1e3,
                     "card_wait_mean_ms": waited[0] / len(ts) * 1e3 if gpu else None})
        print(rows[-1], flush=True)
    K.GpuKernels.finish = finish
    db.close()
    return rows


def ab(root, q, seconds=3.0, repeats=5):
    """Đo xen kẽ trần 8 và 16 trong cùng tiến trình: nạp nhiều câu một lần, rồi nhiều luồng hỏi."""
    db = Database(root, snapshot_every_s=0, max_batch=16)
    col = db.get("b", "c")
    plans = [{n: list(r) for n, r in ranges.items()} or None for _, ranges in PLANS]
    for x in q[:64]:
        col.search(x, 10)

    def agents(count, mixed):
        stop, done = threading.Event(), [0] * count

        def agent(n):
            rng = np.random.default_rng(n)
            while not stop.is_set():
                col.search(q[rng.integers(32)], 10, plans[rng.integers(len(plans))] if mixed else None)
                done[n] += 1

        threads = [threading.Thread(target=agent, args=(n,)) for n in range(count)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        time.sleep(seconds)
        stop.set()
        for t in threads:
            t.join()
        return sum(done) / (time.perf_counter() - t0)

    def bulk():
        t = time.perf_counter()
        for _ in range(4):
            col.search_many(q, 10)
        return 4 * len(q) / (time.perf_counter() - t)

    cases = [("search_many 256", bulk)]
    cases += [(f"{n} agents{' mixed filters' if m else ''}", lambda n=n, m=m: agents(n, m))
              for n in (16, 24, 32, 64) for m in (False, True)]
    rows = []
    for label, run in cases:
        got = {8: [], 16: []}
        for rep in range(repeats):
            for size in (8, 16) if rep % 2 == 0 else (16, 8):
                db.max_batch = col.combiner.limit = size
                got[size].append(run())
        rows.append({"case": label, "qps": {str(s): v for s, v in got.items()}})
        print(label, {s: round(median(v)) for s, v in got.items()}, flush=True)
    db.close()
    return rows


def main():
    root = sys.argv[1]
    q = np.load(synvec_paths.DATA / "queries.npy").astype(np.float32)[:256]
    OUT.write_text(json.dumps({"widths": widths(root, q, True) + widths(root, q, False), "ab": ab(root, q)}, indent=1),
                   encoding="utf-8")


if __name__ == "__main__":
    main()
