"""Đệm kết quả: câu hỏi lặp nhanh thế nào, câu hỏi không lặp mất bao nhiêu.
Chạy: python bench_cache.py [số_hàng=200000] [thư_mục_tạm]   (cần card; thư mục tạm mặc định theo hệ điều hành)."""
import shutil
import sys
import tempfile
import threading
import time

import numpy as np

from synvec import Database

N, D, THREADS, SECS = int(sys.argv[1]) if len(sys.argv) > 1 else 200000, 768, 16, 6
rng = np.random.default_rng(1)
tmp = tempfile.mkdtemp(dir=sys.argv[2] if len(sys.argv) > 2 else None)
def run(cache, pool):
    db = Database(tmp + f"/db{cache}_{pool}_{time.time_ns()}", gpu=0, snapshot_every_s=0, result_cache=cache)
    c = db.create("t", "c", D, scale=1.0)
    for lo in range(0, N, 50000):
        n = min(50000, N - lo)
        c.upsert(np.arange(lo, lo + n), rng.standard_normal((n, D)).astype(np.float32))
    qs = rng.standard_normal((pool, D)).astype(np.float32)
    for q in qs[:8]: c.search(q, 10)
    done = [0]*THREADS; stop = time.time() + SECS
    def w(i):
        r = np.random.default_rng(i); n = 0
        while time.time() < stop:
            c.search(qs[r.integers(pool)], 10); n += 1
        done[i] = n
    ts = [threading.Thread(target=w, args=(i,)) for i in range(THREADS)]
    [t.start() for t in ts]; [t.join() for t in ts]
    info = c.info()["result_cache"]
    print(f"cache={cache} pool={pool}: {sum(done)/SECS:.0f} qps  {info}", flush=True)
    db.close()
run(0, 100000); run(4096, 100000); run(4096, 2000); run(4096, 200)
shutil.rmtree(tmp, ignore_errors=True)
