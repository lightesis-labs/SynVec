"""Đo Qdrant (HNSW, qua cổng gRPC localhost, nhiều tiến trình người hỏi) để so cạnh bench_redis_net.py / bench_http.py.

Cùng dữ liệu (1 triệu vector Cohere 768 chiều, tích vô hướng), cùng 32 câu hỏi, cùng cách đo: người hỏi ở 8 tiến trình,
mỗi người một kết nối giữ nguyên, mỗi ô 5 giây, 3 lượt, lấy trung vị. Độ đúng so với đáp án chính xác float32
(hoà: id nhỏ trước). HNSW dùng m=16, ef_construct=200 như Redis. Qdrant chạy container `synvec-qdrant-bench`
(qdrant/qdrant:latest, cổng gRPC 6341, REST 6340, không đặt giới hạn CPU/RAM).

  python bench_qdrant_net.py load                # nạp 1 triệu điểm, chờ dựng xong chỉ mục
  python bench_qdrant_net.py run --clients 1,8,16,32 --efs 50,100 --seconds 5 --rounds 3
Kết quả: results_qdrant_net.json.
"""
import argparse
import json
import multiprocessing as mp
import platform
import statistics
import sys
import threading
from pathlib import Path
from time import perf_counter as clock, sleep

import numpy as np
from qdrant_client import QdrantClient, models

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synvec_paths  # noqa: E402

DATA, REST, GRPC, COL, K, PROCS, NQ = synvec_paths.DATA, 6340, 6341, "bench", 10, 8, 32


def client():
    return QdrantClient(host="localhost", port=REST, grpc_port=GRPC, prefer_grpc=True, timeout=3600)


def load():
    base = np.load(DATA / "base.npy", mmap_mode="r")
    c = client()
    if c.collection_exists(COL):
        c.delete_collection(COL)
    c.create_collection(
        COL, vectors_config=models.VectorParams(size=base.shape[1], distance=models.Distance.DOT),
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=200),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0))   # dựng một lần sau khi nạp xong
    t0 = clock()
    step = 20_000
    for lo in range(0, len(base), step):
        c.upload_collection(COL, vectors=np.asarray(base[lo:lo + step]), ids=range(lo, min(lo + step, len(base))),
                            batch_size=500, parallel=1, wait=True)
    load_s = clock() - t0
    print(f"nạp {len(base)} điểm: {load_s:.0f}s", flush=True)
    t1 = clock()
    c.update_collection(COL, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10_000))
    while True:
        info = c.get_collection(COL)
        if info.status == models.CollectionStatus.GREEN and (info.indexed_vectors_count or 0) >= len(base) * 0.99:
            break
        sleep(2)
    build_s = clock() - t1
    print(f"dựng HNSW {build_s:.0f}s, đã chỉ mục {info.indexed_vectors_count}", flush=True)
    (HERE / "results_qdrant_load.json").write_text(json.dumps(dict(rows=len(base), load_s=round(load_s, 1), build_s=round(build_s, 1)), indent=1))


def search(c, q, ef, exact=False):
    r = c.query_points(COL, query=q, limit=K, search_params=models.SearchParams(hnsw_ef=ef, exact=exact),
                       with_payload=False, with_vectors=False)
    return [p.id for p in r.points]


def worker(first, count, queries, ef, seconds, start, out):
    lats = []

    def one(i):
        c, k, mine = client(), first + i, []
        search(c, queries[k % len(queries)], ef)
        start.wait()
        stop = clock() + seconds
        while clock() < stop:
            t = clock()
            search(c, queries[k % len(queries)], ef)
            mine.append(clock() - t)
            k += 1
        lats.append(mine)
    ths = [threading.Thread(target=one, args=(i,)) for i in range(count)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    out.put([x for m in lats for x in m])


def cell(clients, queries, ef, seconds):
    procs = min(PROCS, clients)
    share = [clients // procs + (1 if i < clients % procs else 0) for i in range(procs)]
    start, out = mp.Event(), mp.Queue()
    ps, first = [], 0
    for n in share:
        p = mp.Process(target=worker, args=(first, n, queries, ef, seconds, start, out))
        p.start()
        ps.append(p)
        first += n
    sleep(3)
    t0 = clock()
    start.set()
    allv = []
    for _ in ps:
        allv += out.get()
    wall = clock() - t0
    [p.join() for p in ps]
    p50, p99 = np.percentile(allv, [50, 99]) * 1000
    return dict(qps=len(allv) / wall, p50=float(p50), p99=float(p99))


def truth(base, queries):
    exact = np.empty((len(queries), len(base)), np.float32)
    for lo in range(0, len(base), 100_000):
        exact[:, lo:lo + 100_000] = queries @ np.asarray(base[lo:lo + 100_000]).T
    rows = np.arange(len(base))
    return [np.lexsort((rows, -exact[j]))[:K] for j in range(len(queries))]


def recall(c, queries, want, ef, exact=False, reps=3):
    ts, rec = [], []
    for _ in range(reps):
        for j, q in enumerate(queries):
            t = clock()
            f = search(c, q, ef, exact)
            ts.append(clock() - t)
            rec.append(len(set(f) & set(map(int, want[j]))) / K)
    return dict(recall_at_10=round(float(np.mean(rec)), 4), recall_min=round(float(np.min(rec)), 3),
                p50_ms=round(float(np.median(ts)) * 1000, 2))


def run(a):
    base = np.load(DATA / "base.npy", mmap_mode="r")
    queries = np.load(DATA / "queries.npy")[:NQ]
    qs = [q.tolist() for q in queries]
    c = client()
    want = truth(base, queries)
    res = dict(meta=dict(platform=platform.platform(), qdrant=c.info().version if hasattr(c, "info") else "?",
                         rows=len(base), dim=base.shape[1], seconds=a.seconds, rounds=a.rounds, procs=PROCS), rows=[])
    ex = recall(c, qs, want, 100, exact=True, reps=1)
    res["exact_single_client"] = ex
    print("exact", ex, flush=True)
    for ef in map(int, a.efs.split(",")):
        rec = recall(c, qs, want, ef)
        for n in map(int, a.clients.split(",")):
            runs = [cell(n, qs, ef, a.seconds) for _ in range(a.rounds)]
            row = dict(ef=ef, clients=n, recall_at_10=rec["recall_at_10"], recall_min=rec["recall_min"],
                       qps=round(statistics.median(x["qps"] for x in runs), 1),
                       p50_ms=round(statistics.median(x["p50"] for x in runs), 2),
                       p99_ms=round(statistics.median(x["p99"] for x in runs), 2), runs=len(runs))
            res["rows"].append(row)
            print(row, flush=True)
            (HERE / "results_qdrant_net.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=["load", "run"])
    ap.add_argument("--clients", default="1,8,16,32")
    ap.add_argument("--efs", default="50,100")
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    load() if a.step == "load" else run(a)
