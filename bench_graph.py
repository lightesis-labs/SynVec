"""Đo tìm qua đồ thị (graph=L) cạnh tìm chính xác, qua máy chủ HTTP, cùng cách đo với bench_qdrant_net.py:
1 triệu vector Cohere 768 chiều, 32 câu hỏi, người hỏi ở 8 tiến trình, mỗi ô 5 giây, 3 lượt, lấy trung vị, tắt đệm
kết quả. Độ đúng: 512 câu so với đáp án chính xác float32 (hoà: id nhỏ trước).

  python bench_graph.py [--sizes 32,64,128] [--clients 1,8,16,32]
Kết quả: results_graph_net.json. Lưu ý: máy chủ chạy thẳng trên Windows, còn Qdrant đo trong Docker.
"""
import argparse
import json
import multiprocessing as mp
import platform
import shutil
import statistics
import tempfile
import threading
from pathlib import Path
from time import perf_counter as clock, sleep
from types import SimpleNamespace

import numpy as np

import synvec_paths
from bench_http import KEY, Server, gpu_name
from synvec.client import Client

HERE = Path(__file__).resolve().parent
DATA, COL, K, PROCS, NQ = synvec_paths.DATA, "bench", 10, 8, 32


def worker(url, first, count, queries, graph, seconds, start, out):
    lats = []

    def one(i):
        c, k, mine = Client(url, KEY, timeout=120), first + i, []
        c.search(COL, queries[k % len(queries)], K, graph=graph)
        start.wait()
        stop = clock() + seconds
        while clock() < stop:
            t = clock()
            c.search(COL, queries[k % len(queries)], K, graph=graph)
            mine.append(clock() - t)
            k += 1
        lats.append(mine)
    ths = [threading.Thread(target=one, args=(i,)) for i in range(count)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    out.put([x for m in lats for x in m])


def cell(url, clients, queries, graph, seconds):
    procs = min(PROCS, clients)
    start, out = mp.Event(), mp.Queue()
    ps, first = [], 0
    for i in range(procs):
        n = clients // procs + (i < clients % procs)
        ps.append(mp.Process(target=worker, args=(url, first, n, queries, graph, seconds, start, out)))
        ps[-1].start()
        first += n
    sleep(3)
    t0 = clock()
    start.set()
    lat = [x for _ in ps for x in out.get(timeout=seconds + 180)]
    wall = clock() - t0
    [p.join() for p in ps]
    p50, p99 = np.percentile(lat, [50, 99]) * 1000
    return dict(qps=len(lat) / wall, p50=float(p50), p99=float(p99))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sizes", default="32,64,128")
    ap.add_argument("--clients", default="1,8,16,32")
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    base = np.load(DATA / "base.npy", mmap_mode="r")
    queries = np.load(DATA / "queries.npy")[:512]
    exact = np.empty((len(queries), len(base)), np.float32)
    for lo in range(0, len(base), 100_000):
        exact[:, lo:lo + 100_000] = queries @ np.asarray(base[lo:lo + 100_000]).T
    rows = np.arange(len(base))
    want = [set(np.lexsort((rows, -e))[:K].tolist()) for e in exact]
    del exact

    tmp = Path(tempfile.mkdtemp(prefix="synvec_graph_"))
    server = Server(HERE, tmp / "s", SimpleNamespace(tls_cert=None, tls_key=None, gpu=0, cache=False))
    try:
        c = Client(server.url, KEY, timeout=1800)
        c.call("POST", "/v1/collections", dict(name=COL, dim=base.shape[1], normalize=True))
        t0 = clock()
        for lo in range(0, len(base), 8192):
            c.upsert(COL, range(lo, min(lo + 8192, len(base))), np.asarray(base[lo:lo + 8192]))
        load_s = clock() - t0
        print(f"nạp {load_s:.0f}s", flush=True)
        t0 = clock()
        info = c.build_graph(COL)
        build_s = clock() - t0
        print(f"dựng đồ thị {build_s:.0f}s {info}", flush=True)
        res = dict(meta=dict(platform=platform.platform(), gpu=gpu_name(), rows=len(base), dim=base.shape[1],
                             seconds=a.seconds, rounds=a.rounds, procs=PROCS, load_s=round(load_s, 1),
                             graph_build_s=round(build_s, 1), graph=info), rows=[])
        for graph in [None] + [int(s) for s in a.sizes.split(",")]:
            hits, lat = 0, []
            for q, truth in zip(queries, want):
                t = clock()
                found = c.search(COL, q, K, graph=graph)
                lat.append(clock() - t)
                hits += len({h["id"] for h in found} & truth)
            recall, single = hits / (K * len(queries)), float(np.median(lat)) * 1000
            print(f"graph={graph}: recall@10 {recall:.4f}, một người hỏi nối tiếp p50 {single:.2f} ms", flush=True)
            for n in map(int, a.clients.split(",")):
                runs = [cell(server.url, n, queries[:NQ], graph, a.seconds) for _ in range(a.rounds)]
                row = dict(graph=graph, clients=n, recall_at_10=round(recall, 4), single_p50_ms=round(single, 2))
                for f in ("qps", "p50", "p99"):
                    row[f] = round(statistics.median(r[f] for r in runs), 2)
                res["rows"].append(row)
                print(row, flush=True)
                (HERE / "results_graph_net.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                                             encoding="utf-8")
    finally:
        server.stop()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
    print("BENCHDONE", flush=True)
