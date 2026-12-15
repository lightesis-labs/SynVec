"""Đo chi phí các tính năng mới của SynVec trên 1 triệu vector Cohere 768 chiều (card, cùng máy với redis_bench.py).

Mỗi ca: độ trễ một câu hỏi (p50 / p95, ms) trên 32 câu thật, 3 lượt; thêm 8 người hỏi cùng lúc (câu/giây).
Cột: g số 0..9, lang chữ (vi 50 %, en 30 %, fr 15 %, de 5 %), tags (1-3 nhãn trong 20 nhãn), ttl.
Chạy: cd H:\\SynVec; python bench_features.py [--rows N]   -> results_features.json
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

LANGS, TAGS = ["vi", "en", "fr", "de"], [f"t{i}" for i in range(20)]
RECENCY = """
def score(sim: f32, g: i32, tran: i32, thuong: f32) -> f32:
    if g > tran:
        return SKIP
    return sim + thuong * f32(g)
"""


def pct(xs):
    return [round(float(x) * 1000, 2) for x in np.percentile(xs, [50, 95])]


def timed(fn, queries, reps=3):
    for q in queries[:4]:
        fn(q)
    ts = []
    for _ in range(reps):
        for q in queries:
            t = clock()
            fn(q)
            ts.append(clock() - t)
    return pct(ts)


def concurrent(fn, queries, threads=8, seconds=5.0):
    done, stop = [0] * threads, time.monotonic() + seconds

    def work(i):
        j = i
        while time.monotonic() < stop:
            fn(queries[j % len(queries)])
            j += threads
            done[i] += 1

    ts = [threading.Thread(target=work, args=(i,)) for i in range(threads)]
    t0 = clock()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return round(sum(done) / (clock() - t0), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1_000_000)
    n = ap.parse_args().rows
    rng = np.random.default_rng(2026)
    base = np.load(synvec_paths.DATA / "base.npy", mmap_mode="r")[:n]
    queries = np.load(synvec_paths.DATA / "queries.npy")[:32].astype(np.float32)
    tmp = Path(tempfile.mkdtemp(prefix="synvec_feat_"))
    db = Database(tmp / "db", gpu=0, snapshot_every_s=0)
    try:
        col = db.create("t", "c", base.shape[1], ["g", {"name": "lang", "type": "text"},
                                                  {"name": "tags", "type": "tags", "max": 3}], normalize=True, ttl=True)
        g = rng.integers(0, 10, n)
        lang = rng.choice(LANGS, n, p=[0.5, 0.3, 0.15, 0.05])
        tags = [[TAGS[j] for j in rng.choice(20, rng.integers(1, 4), replace=False)] for _ in range(n)]
        t0 = clock()
        for lo in range(0, n, 20_000):
            hi = min(n, lo + 20_000)
            col.upsert(list(range(lo, hi)), np.asarray(base[lo:hi], np.float32),
                       [{"g": int(g[i]), "lang": str(lang[i]), "tags": tags[i]} for i in range(lo, hi)],
                       ttl_s=86400 * 365)
        load_s = round(clock() - t0, 1)
        col.set_program("recency", RECENCY)
        col.search(queries[0], 10)
        seen = [int(h["id"]) for h in col.search(queries[1], 1000)]
        cases = {
            "thường (k=10)": lambda q: col.search(q, 10),
            "lọc số g=3 (đường nhanh)": lambda q: col.search(q, 10, {"g": 3}),
            "lọc chữ lang=vi": lambda q: col.search(q, 10, {"lang": "vi"}),
            "lọc chữ lang=de (5 %)": lambda q: col.search(q, 10, {"lang": "de"}),
            "lọc tags có t3 hoặc t7": lambda q: col.search(q, 10, {"tags": {"any": ["t3", "t7"]}}),
            "lọc OR: g=1 hoặc lang=fr": lambda q: col.search(q, 10, {"$or": [{"g": 1}, {"lang": "fr"}]}),
            "lọc NOT lang=vi": lambda q: col.search(q, 10, {"lang": {"not": "vi"}}),
            "loại 1000 id đã xem": lambda q: col.search(q, 10, exclude_ids=seen),
            "ngưỡng min_score": lambda q: col.search(q, 10, min_score=0.5),
            "gộp nhóm theo g (k=10)": lambda q: col.search(q, 10, group_by="g"),
            "đa dạng hoá 0.5 (k=10)": lambda q: col.search(q, 10, diversity=0.5),
            "chương trình điểm (loại g>6, thưởng)": lambda q: col.search(q, 10, program="recency",
                                                                          args=dict(tran=6, thuong=0.01)),
            "chương trình + lọc OR + loại id": lambda q: col.search(
                q, 10, {"$or": [{"g": 1}, {"lang": "fr"}]}, program="recency", args=dict(tran=6, thuong=0.01),
                exclude_ids=seen),
        }
        out = {}
        for name, fn in cases.items():
            p50, p95 = timed(fn, queries)
            out[name] = dict(p50_ms=p50, p95_ms=p95, qps_8_clients=concurrent(fn, queries))
            print(f"{name:42s} p50 {p50:8.2f} ms  p95 {p95:8.2f} ms  8 người: {out[name]['qps_8_clients']} câu/s", flush=True)
        # đối chứng cùng lượt chạy: bộ không có cột nào, xen kẽ với bộ có 3 cột chữ/nhãn + ttl (để loại nhiễu card dùng chung)
        col0 = db.create("t", "c0", base.shape[1], [], normalize=True)
        for lo in range(0, n, 20_000):
            hi = min(n, lo + 20_000)
            col0.upsert(list(range(lo, hi)), np.asarray(base[lo:hi], np.float32))
        col0.search(queries[0], 10)
        a, b = [], []
        for _ in range(5):
            for q in queries:
                t = clock(); col0.search(q, 10); a.append(clock() - t)
                t = clock(); col.search(q, 10); b.append(clock() - t)
        out["đối chứng xen kẽ: bộ không cột"] = dict(p50_ms=pct(a)[0], p95_ms=pct(a)[1])
        out["đối chứng xen kẽ: bộ có cột chữ/nhãn/ttl"] = dict(p50_ms=pct(b)[0], p95_ms=pct(b)[1])
        print(out["đối chứng xen kẽ: bộ không cột"], out["đối chứng xen kẽ: bộ có cột chữ/nhãn/ttl"], flush=True)
        batch = np.asarray(base[:100], np.float32) * 1.0
        t = clock()
        res = col.add_if_new(list(range(10 ** 7, 10 ** 7 + 100)), batch, 0.95)
        out["add_if_new 100 vector (đều đã có)"] = dict(ms=round((clock() - t) * 1000, 1), added=len(res["added"]),
                                                      duplicates=len(res["duplicates"]))
        print(out["add_if_new 100 vector (đều đã có)"])
        result = dict(rows=n, dim=int(base.shape[1]), load_s=load_s, cases=out, machine=platform.platform(),
                      note="mỗi ca 32 câu x 3 lượt; 8 người = 8 luồng hỏi liên tục 5 giây")
        (HERE / "results_features.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    finally:
        db.close()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
