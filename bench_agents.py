"""Nhiều agent cùng hỏi CSDL SynVec trên 1 triệu vector: gộp câu (max_batch=8) so với từng câu (max_batch=1).

Mỗi agent là một luồng hỏi liên tục, mỗi câu chọn ngẫu nhiên một câu hỏi và một bộ lọc (không lọc + 8 bộ lọc của
redis_bench.PLANS). Mọi câu trả lời được so với đáp án khi hỏi một mình. Lần chạy "có ghi": một luồng ghi rồi xoá
~1000 hàng/giây các vector nhiễu ngẫu nhiên (không lọt top 10 nên đáp án phải giữ nguyên).
Hai đường: gọi thẳng thư viện, và qua HTTP tới máy chủ chạy ở tiến trình riêng.

Chạy: python bench_agents.py --root <thư mục tạm, dựng nếu chưa có> [--seconds 5]
"""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from time import perf_counter as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from redis_bench import PLANS, Data, pct  # noqa: E402
from synvec import Database  # noqa: E402
from synvec.client import Client  # noqa: E402
from synvec.server import hash_key  # noqa: E402

OUT = HERE / "results_db_agents.json"
AGENTS, BATCHES, K, SEED = (1, 2, 4, 8, 16), (1, 8), 10, 2026
WRITE_ROWS, WRITE_EVERY = 100, 0.1


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def build(root, data):
    db = Database(root, snapshot_every_s=0)
    try:
        col = db.create("b", "c", data.dim, list(data.cols), scale=data.scale)
        for lo in range(0, data.n, 10_000):
            hi = min(lo + 10_000, data.n)
            cols = [dict(zip(data.cols, v)) for v in zip(*(data.cols[c][lo:hi].tolist() for c in data.cols))]
            col.upsert(range(lo, hi), np.asarray(data.base[lo:hi]), cols)
    finally:
        db.close()


def scenario(agents, seconds, search, write, data, truth, plans, noise_cols):
    """search(agent, query, filter) -> list id; write(ids, vecs, cols, delete_ids) hoặc None."""
    stop = threading.Event()
    lat, wrong, errors, written = [], [], [], [0]

    def guard(fn, *a):
        try:
            fn(*a)
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))
            stop.set()

    def agent(n):
        rng = np.random.default_rng((SEED, n))
        while not stop.is_set():
            i, p = int(rng.integers(len(data.queries))), int(rng.integers(len(plans)))
            t = clock()
            ids = search(n, data.queries[i], plans[p])
            lat.append(clock() - t)
            if ids != truth[i, p]:
                wrong.append((i, p))

    def writer():
        rng = np.random.default_rng(SEED + 1)
        norm = float(np.median(np.linalg.norm(data.base[::1000], axis=1)))
        at = 10_000_000 + int(time.time()) % 1_000_000 * 100
        while not stop.is_set():
            begin = clock()
            v = rng.standard_normal((WRITE_ROWS, data.dim)).astype(np.float32)
            v *= norm / np.linalg.norm(v, axis=1, keepdims=True)
            write(list(range(at, at + WRITE_ROWS)), v, noise_cols)
            written[0] += WRITE_ROWS
            at += WRITE_ROWS
            stop.wait(max(0.0, WRITE_EVERY - (clock() - begin)))

    threads = [threading.Thread(target=guard, args=(agent, n)) for n in range(agents)]
    if write:
        threads.append(threading.Thread(target=guard, args=(writer,)))
    t0 = clock()
    for t in threads:
        t.start()
    stop.wait(seconds)
    stop.set()
    for t in threads:
        t.join()
    elapsed = clock() - t0
    if errors:
        raise RuntimeError(errors[0])
    out = dict(agents=agents, write=bool(write), queries=len(lat), qps=round(len(lat) / elapsed, 1),
               latency_ms=pct(lat), wrong=len(wrong))
    if write:
        out["written_rows_s"] = round(written[0] / elapsed)
    return out


def in_process(root, data, truth, plans, noise_cols, seconds, batch):
    db = Database(root, snapshot_every_s=0, max_batch=batch)
    try:
        col = db.get("b", "c")
        for p in plans:
            col.search(data.queries[0], K, p)

        def search(_, q, flt):
            return [h["id"] for h in col.search(q, K, flt)]

        def write(ids, v, cols):
            col.upsert(ids, v, cols)
            col.delete(ids)

        scenario(1, seconds, search, None, data, truth, plans, noise_cols)    # làm nóng: trang tệp, xung card
        for with_write in (False, True):
            for agents in AGENTS:
                before = col.info()
                r = scenario(agents, seconds, search, write if with_write else None, data, truth, plans, noise_cols)
                after = col.info()
                r["per_scan"] = round((after["searches"] - before["searches"]) /
                                      max(1, after["scans"] - before["scans"]), 2)
                yield r
    finally:
        db.close()


def over_http(root, data, truth, plans, noise_cols, seconds, batch):
    cfg = Path(root) / "bench_cfg.json"
    cfg.write_text(json.dumps(dict(root=str(root), host="127.0.0.1", port=0, gpu=0, snapshot_every_s=0,
                                   max_batch=batch, tenants={"b": {"keys": {hash_key("k"): "admin"}}})),
                   encoding="utf-8")
    server = subprocess.Popen([sys.executable, "-m", "synvec", "serve", "--config", str(cfg)], cwd=HERE,
                              stdout=subprocess.PIPE, text=True, encoding="utf-8",
                              env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    try:
        line = server.stdout.readline()
        found = re.search(r"http://\S+", line)
        if not found:
            raise RuntimeError(f"máy chủ không khởi động: {line!r}")
        with Client(found.group(0), "k") as client:
            cols = {n: [c[n] for c in noise_cols] for n in data.cols}

            def search(_, q, flt):
                return [h["id"] for h in client.search("c", q, K, flt)]

            def write(ids, v, _):
                client.upsert("c", ids, v, cols)
                client.delete("c", ids)

            for p in plans:
                search(0, data.queries[0], p)
            scenario(1, seconds, search, None, data, truth, plans, noise_cols)
            for with_write in (False, True):
                for agents in AGENTS:
                    before = client.info("c")
                    r = scenario(agents, seconds, search, write if with_write else None, data, truth, plans,
                                 noise_cols)
                    after = client.info("c")
                    r["per_scan"] = round((after["searches"] - before["searches"]) /
                                          max(1, after["scans"] - before["scans"]), 2)
                    yield r
    finally:
        server.terminate()
        server.wait()
        cfg.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seconds", type=float, default=5.0)
    a = ap.parse_args()
    data = Data(False)
    root = Path(a.root)
    if not root.exists():
        log("dựng CSDL 1 triệu hàng ở", root)
        build(root, data)
    plans = [{n: list(r) for n, r in ranges.items()} or None for _, ranges in PLANS]
    pick = np.random.default_rng(SEED).integers(data.n, size=WRITE_ROWS)
    noise_cols = [{n: int(data.cols[n][i]) for n in data.cols} for i in pick]
    db = Database(root, snapshot_every_s=0, max_batch=1)
    try:
        col = db.get("b", "c")
        truth = {(i, p): [h["id"] for h in col.search(q, K, f)]
                 for i, q in enumerate(data.queries) for p, f in enumerate(plans)}
        gpu = db.gpu.name
    finally:
        db.close()
    out = dict(gpu=gpu, os=platform.platform(), python=platform.python_version(), numpy=np.__version__,
               n=data.n, dim=data.dim, queries=len(data.queries), filters=len(plans), seconds=a.seconds,
               latency_percentiles=[50, 95, 99, 100], runs=[])
    for path, run in (("library", in_process), ("http", over_http)):
        for batch in BATCHES:
            for r in run(root, data, truth, plans, noise_cols, a.seconds, batch):
                row = dict(path=path, max_batch=batch, **r)
                out["runs"].append(row)
                log(json.dumps(row))
                OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
