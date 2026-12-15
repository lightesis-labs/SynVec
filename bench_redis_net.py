"""Đo Redis 8 (HNSW, qua cổng mạng localhost, nhiều tiến trình người hỏi) để so cạnh bench_http.py của SynVec.

Cùng cách đo với bench_http.py: người hỏi chạy ở nhiều tiến trình riêng (mỗi người hỏi một kết nối giữ nguyên),
mỗi ô 5 giây, 3 lượt, lấy trung vị. Câu hỏi là 32 vector Cohere thật; độ đúng so với đáp án chính xác float32.
Cần Redis đã nạp dữ liệu: `python redis_bench.py load` (container synvec-redis-bench, cổng 6390).

  python bench_redis_net.py --clients 1,8,16,32 --efs 50,100 --seconds 5 --rounds 3
Kết quả: results_redis_net.json.
"""
import argparse
import json
import multiprocessing as mp
import platform
import statistics
import sys
import threading
from pathlib import Path
from time import perf_counter as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import redis_bench as rb  # noqa: E402

PROCS = 8


def worker(first, count, blobs, ef, seconds, start, out):
    extra = f"EF_RUNTIME {ef}"
    lats, done = [], [0] * count
    start.wait()
    stop = clock() + seconds

    def one(i):
        r = rb.client()
        k = first + i
        mine = []
        while clock() < stop:
            t = clock()
            rb.knn(r, "hnsw", blobs[k % len(blobs)], {}, extra)
            mine.append(clock() - t)
            k += 1
        lats.append(mine)
    ths = [threading.Thread(target=one, args=(i,)) for i in range(count)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    out.put([x for m in lats for x in m])


def cell(clients, blobs, ef, seconds):
    procs = min(PROCS, clients)
    share = [clients // procs + (1 if i < clients % procs else 0) for i in range(procs)]
    start, out = mp.Event(), mp.Queue()
    ps, first = [], 0
    for n in share:
        p = mp.Process(target=worker, args=(first, n, blobs, ef, seconds, start, out))
        p.start()
        ps.append(p)
        first += n
    t0 = clock()
    start.set()
    allv = []
    for _ in ps:
        allv += out.get()
    wall = clock() - t0
    [p.join() for p in ps]
    p50, p95, p99, _ = rb.pct(allv)
    return dict(qps=len(allv) / wall, p50=p50, p99=p99)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clients", default="1,8,16,32")
    ap.add_argument("--efs", default="50,100")
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    data = rb.Data(False)
    r = rb.client()
    if r.dbsize() < data.n:
        raise SystemExit("chưa nạp dữ liệu (python redis_bench.py load)")
    extra = ("HNSW", "12", "TYPE", "FLOAT32", "DIM", str(data.dim), "DISTANCE_METRIC", "IP", "M", "16",
             "EF_CONSTRUCTION", "200", "EF_RUNTIME", "100")
    try:
        r.execute_command("FT.DROPINDEX", "hnsw")
    except rb.redis.ResponseError:
        pass
    r.execute_command(*rb.schema("hnsw", extra))
    build_s, _ = rb.wait_indexed(r, "hnsw")
    print(f"dựng HNSW {build_s:.0f}s", flush=True)
    blobs = [q.tobytes() for q in data.queries]
    res = dict(meta=dict(platform=platform.platform(), redis=r.info("server")["redis_version"], build_s=round(build_s, 1),
                         rows=data.n, dim=data.dim, seconds=a.seconds, rounds=a.rounds, procs=PROCS), rows=[])
    for ef in map(int, a.efs.split(",")):
        rec = rb.timed_plan(r, "hnsw", data, blobs, {}, f"EF_RUNTIME {ef}", 1)
        for c in map(int, a.clients.split(",")):
            runs = [cell(c, blobs, ef, a.seconds) for _ in range(a.rounds)]
            row = dict(ef=ef, clients=c, recall_at_10=rec["recall_at_10"], recall_min=rec["recall_min"],
                       qps=round(statistics.median(x["qps"] for x in runs), 1),
                       p50_ms=round(statistics.median(x["p50"] for x in runs), 2),
                       p99_ms=round(statistics.median(x["p99"] for x in runs), 2), runs=len(runs))
            res["rows"].append(row)
            print(row, flush=True)
            (HERE / "results_redis_net.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    r.execute_command("FT.DROPINDEX", "hnsw")


if __name__ == "__main__":
    main()
