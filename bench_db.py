"""Đo CSDL SynVec hoàn chỉnh (gói synvec) trên Cohere 1 triệu x 768, cùng dữ liệu/cột/đáp án với SO_VOI_REDIS.md.

Đo: nạp bền (SQLite FULL sync), tìm trên card (không lọc + 8 bộ lọc), ghi nhỏ khi đã lớn, mở lại từ ảnh chụp,
đoạn chép tạm lên card khi vượt hạn mức, chạy CPU, qua mạng (1 và nhiều người hỏi), dựng lại từ SQLite.
Đáp án đúng: float32 chính xác (redis_bench.Data), tính SAU vòng đo để card không hạ xung giữa chừng.

Chạy: python bench_db.py [--quick] [--root D:/thu-muc-tam]   (JSON ra results_db.json, tiến độ ra stderr)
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
from redis_bench import PLANS, Data, pct, recall  # noqa: E402
from synvec import Database  # noqa: E402
from synvec.client import Client  # noqa: E402
from synvec.server import hash_key, serve  # noqa: E402

OUT = HERE / "results_db.json"
K, REPS, BATCH = 10, 3, 10_000


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def save(results):
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


def open_db(root, **kw):
    t = clock()
    db = Database(root, snapshot_every_s=0, **kw)
    return db, round(clock() - t, 2)


def search_plans(col, data, plans, reps=REPS):
    out = []
    for name, ranges in plans:
        flt = {n: list(r) for n, r in ranges.items()} or None
        for q in data.queries[:4]:                     # làm nóng card trước mỗi vòng
            col.search(q, K, flt)
        ts, found = [], []
        for _ in range(reps):
            for q in data.queries:
                t = clock()
                hits = col.search(q, K, flt)
                ts.append(clock() - t)
                found.append([h["id"] for h in hits])
        nq = len(data.queries)
        rec = [recall(found[i], data.truth(i % nq, ranges)) for i in range(len(found))]
        out.append(dict(filter=name, latency_ms=pct(ts), recall_at_10=round(float(np.mean(rec)), 4),
                        recall_min=round(float(np.min(rec)), 3)))
        log(f"  {name}: p50 {out[-1]['latency_ms'][0]} ms, recall {out[-1]['recall_at_10']}")
    return out


def http_bench(root, data, seconds):
    cfg = dict(root=str(root), host="127.0.0.1", port=0, gpu=0, snapshot_every_s=0,
               tenants={"bench": {"keys": {hash_key("k"): "admin"}}})
    got = threading.Event()
    box = {}

    def ready(httpd, db, followers):
        box.update(httpd=httpd, db=db)
        got.set()

    th = threading.Thread(target=serve, args=(cfg, ready), daemon=True)
    t = clock()
    th.start()
    got.wait()
    start_s = round(clock() - t, 2)
    url = "http://127.0.0.1:%d" % box["httpd"].server_address[1]
    c = Client(url, "k")
    for q in data.queries[:4]:
        c.search("cohere", q, K)
    ts = []
    for _ in range(REPS):
        for q in data.queries:
            t = clock()
            c.search("cohere", q, K)
            ts.append(clock() - t)
    out = dict(server_start_s=start_s, one_client_latency_ms=pct(ts), throughput={})
    for n in (2, 4, 8):
        stop, counts = time.time() + seconds, [0] * n

        def worker(i):
            cl = Client(url, "k")
            j = i
            while time.time() < stop:
                cl.search("cohere", data.queries[j % len(data.queries)], K)
                counts[i] += 1
                j += n

        ws = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for w in ws:
            w.start()
        for w in ws:
            w.join()
        out["throughput"][str(n)] = round(sum(counts) / seconds, 1)
        log(f"  http {n} người hỏi: {out['throughput'][str(n)]} câu/giây")
    box["httpd"].shutdown()
    th.join()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--root", default=None, help="thư mục dữ liệu tạm (mặc định: thư mục tạm của hệ điều hành)")
    args = ap.parse_args()
    base = Path(args.root) if args.root else Path(tempfile.mkdtemp(prefix="synvec_bench_"))
    root = base / "db"
    if root.exists():
        shutil.rmtree(root)
    log("dữ liệu và đáp án chính xác...")
    data = Data(args.quick)
    n = data.n
    import synbit.cuda as cu
    res = dict(machine=dict(platform=platform.platform(), python=platform.python_version(), numpy=np.__version__,
                            gpu=cu.Gpu(0).name),
               n=n, dim=data.dim, queries=len(data.queries), reps=REPS, k=K, scale=data.scale, batch=BATCH)

    db, _ = open_db(root, gpu=0)
    col = db.create("bench", "cohere", data.dim, list(data.cols), scale=data.scale)
    log("nạp...")
    t0 = clock()
    for lo in range(0, n, BATCH):
        hi = min(n, lo + BATCH)
        cols = [dict(zip(data.cols, vals)) for vals in zip(*(data.cols[c][lo:hi].tolist() for c in data.cols))]
        col.upsert(range(lo, hi), np.asarray(data.base[lo:hi]), cols)
        if lo // BATCH % 10 == 0:
            log(f"  {hi} hàng, {hi / (clock() - t0):.0f} hàng/giây")
    load_s = clock() - t0
    t = clock()
    snap = col.snapshot()
    res["load"] = dict(seconds=round(load_s, 1), rows_per_s=round(n / load_s), snapshot_s=round(clock() - t, 2),
                       snapshot_bytes=snap["bytes"], disk_bytes=sum(p.stat().st_size for p in root.rglob("*")
                                                                     if p.is_file()), info=col.info())
    log("nạp xong", res["load"]["seconds"], "giây")
    save(res)

    log("tìm trên card (đoạn nằm sẵn)...")
    res["gpu_resident"] = search_plans(col, data, PLANS)
    save(res)

    log("ghi nhỏ khi đã lớn (100 hàng/lần, ghi đè hàng có sẵn)...")
    rng = np.random.default_rng(1)
    ts = []
    for _ in range(50):
        ids = rng.choice(n, 100, replace=False)
        cols = [dict(zip(data.cols, (int(data.cols[c][i]) for c in data.cols))) for i in ids]
        t = clock()
        col.upsert(ids, np.asarray(data.base[ids]), cols)
        ts.append(clock() - t)
    res["small_writes_100_rows_ms"] = pct(ts)
    t = clock()
    db.close()
    res["close_s"] = round(clock() - t, 2)
    save(res)

    log("mở lại từ ảnh chụp...")
    db, s = open_db(root, gpu=0)
    res["reopen_snapshot"] = dict(seconds=s, recovery=db.get("bench", "cohere").recovery)
    db.close()

    # 1 triệu hàng nằm trong một đoạn (segment_rows mặc định 2^20): hạn mức 1 byte buộc chép đoạn lên theo từng câu hỏi
    log("đoạn chép tạm (không đoạn nào nằm sẵn trên card)...")
    db, _ = open_db(root, gpu=0, gpu_budget_bytes=1)
    col = db.get("bench", "cohere")
    res["streamed_all"] = dict(budget_bytes=1, resident_segments=col.info()["resident_segments"],
                               segments=col.info()["segments"], search=search_plans(col, data, PLANS[:1]))
    db.close()
    save(res)

    log("CPU...")
    db, _ = open_db(root, gpu=None)
    res["cpu"] = search_plans(db.get("bench", "cohere"), data, PLANS[:2], reps=1)
    db.close()
    save(res)

    log("qua mạng...")
    res["http"] = http_bench(root, data, 5 if args.quick else 15)
    save(res)

    log("dựng lại từ SQLite (bỏ ảnh chụp)...")
    (root / "bench" / "cohere" / "snapshot.bin").unlink()
    db, s = open_db(root, gpu=0)
    col = db.get("bench", "cohere")
    res["reopen_rebuild"] = dict(seconds=s, recovery=col.recovery)
    res["after_rebuild"] = search_plans(col, data, PLANS[:1], reps=1)
    db.close()
    save(res)
    log(json.dumps({k: v for k, v in res.items() if k in ("load", "reopen_snapshot", "reopen_rebuild")},
                   ensure_ascii=False))
    shutil.rmtree(root)


if __name__ == "__main__":
    main()
