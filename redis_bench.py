"""Đo đối đầu SynVec (card, 8 bit) với Redis 8 (tìm vector bằng CPU, trong Docker) trên CÙNG dữ liệu và câu hỏi.

Dữ liệu: 1 triệu vector Cohere 768 chiều (float32) + 4 cột số nguyên tổng hợp của filtered.py (hạt giống 2026).
Độ đúng: so với kết quả CHÍNH XÁC tính bằng NumPy float32 (tích vô hướng, hoà: id nhỏ trước) trên đúng tập hàng thoả
bộ lọc; recall@10 = số hàng trùng / 10, trung bình theo câu. Hai bên đều chấm bằng tích vô hướng (IP).

Redis chạy ở container riêng `synvec-redis-bench` (cổng 6390, redis:8, không lưu đĩa: --save "" --appendonly no).
Các bước (mỗi bước ghi vào results_redis.json, chạy lại được riêng):
  load    nạp 1 triệu hash (vector float32 + 4 cột) vào Redis.
  flat    chỉ mục FLAT (chính xác, quét hết) -> độ trễ, đồng thời nhiều client, bộ lọc.
  hnsw    chỉ mục HNSW (xấp xỉ; M=16, EF_CONSTRUCTION=200) -> thời gian dựng, quét EF_RUNTIME, bộ lọc.
  synvec  SynVec (card): không lọc và các bộ lọc ở trên; đồng thời nhiều agent tính ở concurrent_agents.py.
Chạy: cd H:\\SynVec; python redis_bench.py <bước> [--quick]
Chỉ số độ trễ tính ở phía client Python; Redis qua Docker Desktop (mạng localhost) nên có thêm độ trễ PING (đo riêng, ghi kèm).
"""
import argparse
import json
import platform
import sys
import threading
import time
from pathlib import Path
from time import perf_counter as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synvec_paths  # noqa: E402,F401
import filtered as flt  # noqa: E402
import compaction as cp  # noqa: E402

import redis  # noqa: E402

PORT, N_QUERIES, K, REPS = 6390, 32, 10, 3
OUT = HERE / "results_redis.json"
DATA = synvec_paths.DATA
VEC = "v"


def load_results():
    return json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}


def save_section(name, value):
    r = load_results()
    r[name] = value
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")


def client():
    return redis.Redis(port=PORT, protocol=2, decode_responses=False, socket_timeout=3600)


def pct(xs):
    return [round(float(x) * 1000, 3) for x in np.percentile(xs, [50, 95, 99, 100])]


def ping_ms(r, n=500):
    ts = []
    for _ in range(n):
        t = clock()
        r.ping()
        ts.append(clock() - t)
    return pct(ts)


class Data:
    """Vector, câu hỏi, 4 cột bảng, và đáp án chính xác float32 cho từng bộ lọc."""

    def __init__(self, quick):
        self.base = np.load(DATA / "base.npy", mmap_mode="r")
        self.queries = np.load(DATA / "queries.npy")[:N_QUERIES]
        if quick:
            self.base, self.queries = self.base[:50_000], self.queries[:8]
        self.n, self.dim = self.base.shape
        sample = self.base[::max(1, self.n // 100_000)]
        self.scale = float(np.quantile(np.abs(sample), 0.999))
        self.ref = cp.Reference(self.base, self.queries, self.scale)
        self.cols = flt.make_columns(self.n, self.ref, len(self.queries), 100)
        # điểm chính xác float32 của mọi hàng cho mọi câu: [nq, n] (128 MB ở 1 triệu)
        self.exact = np.empty((len(self.queries), self.n), np.float32)
        for lo in range(0, self.n, 100_000):
            self.exact[:, lo:lo + 100_000] = self.queries @ np.asarray(self.base[lo:lo + 100_000]).T

    def truth(self, j, ranges):
        rows = np.flatnonzero(flt.host_mask(self.cols, ranges))
        if not len(rows):
            return rows
        vals = self.exact[j, rows]
        return rows[np.lexsort((rows, -vals))[:K]]


def recall(found, want):
    if not len(want):
        return 1.0 if not len(found) else 0.0
    return len(set(map(int, found)) & set(map(int, want))) / len(want)


def filter_text(ranges):
    if not ranges:
        return "*"
    return " ".join(f"@{n}:[{lo} {hi}]" for n, (lo, hi) in ranges.items())


def knn(r, index, blob, ranges, extra=""):
    query = f"({filter_text(ranges)})=>[KNN {K} @{VEC} $q {extra} AS d]"
    res = r.execute_command("FT.SEARCH", index, query, "PARAMS", "2", "q", blob, "SORTBY", "d", "RETURN", "1", "d",
                            "LIMIT", "0", str(K), "DIALECT", "2")
    return [int(res[i][2:]) for i in range(1, len(res), 2)]       # khoá "d:<hàng>"


PLANS = [("không lọc", {})] + [(n, rg) for n, rg in flt.PLANS]


def timed_plan(r, index, data, blobs, ranges, extra="", reps=REPS):
    ts, rec = [], []
    want = [data.truth(j, ranges) for j in range(len(blobs))]
    for _ in range(reps):
        for j, b in enumerate(blobs):
            t = clock()
            found = knn(r, index, b, ranges, extra)
            ts.append(clock() - t)
            rec.append(recall(found, want[j]))
    return dict(latency_ms=pct(ts), recall_at_10=round(float(np.mean(rec)), 4), recall_min=round(float(np.min(rec)), 3))


def concurrent(index, blobs, ranges, extra, clients, seconds):
    stop = clock() + seconds
    counts, lats = [0] * clients, [[] for _ in range(clients)]

    def work(i):
        r = client()
        k = i
        while clock() < stop:
            t = clock()
            knn(r, index, blobs[k % len(blobs)], ranges, extra)
            lats[i].append(clock() - t)
            counts[i] += 1
            k += 1
    ths = [threading.Thread(target=work, args=(i,)) for i in range(clients)]
    t0 = clock()
    [t.start() for t in ths]
    [t.join() for t in ths]
    wall = clock() - t0
    flat = [x for l in lats for x in l]
    return dict(clients=clients, queries_per_s=round(sum(counts) / wall, 1), latency_ms=pct(flat))


def schema(kind, extra=()):
    return ["FT.CREATE", kind, "ON", "HASH", "PREFIX", "1", "d:", "SCHEMA",
            "loai", "NUMERIC", "nam", "NUMERIC", "chu", "NUMERIC", "xa", "NUMERIC",
            VEC, "VECTOR", *extra]


def wait_indexed(r, index, timeout=3600):
    t0 = clock()
    while True:
        info = r.execute_command("FT.INFO", index)
        if isinstance(info, dict):
            d = {(k.decode() if isinstance(k, bytes) else k): v for k, v in info.items()}
        else:
            d = {(info[i].decode() if isinstance(info[i], bytes) else info[i]): info[i + 1] for i in range(0, len(info), 2)}
        pct_done = float(d.get("percent_indexed", 1))
        if pct_done >= 1.0 and int(d.get("indexing", 0)) == 0:
            return clock() - t0, d
        if clock() - t0 > timeout:
            raise SystemExit("dựng chỉ mục quá lâu")
        time.sleep(2)


def mem_mb(r):
    return round(r.info("memory")["used_memory"] / 2**20, 1)


def step_load(data, quick):
    r = client()
    r.flushall()
    t = clock()
    for lo in range(0, data.n, 2000):
        pipe = r.pipeline(transaction=False)
        chunk = np.asarray(data.base[lo:lo + 2000])
        for i in range(len(chunk)):
            row = lo + i
            pipe.hset(f"d:{row}", mapping={VEC: chunk[i].tobytes(), "loai": int(data.cols["loai"][row]),
                                           "nam": int(data.cols["nam"][row]), "chu": int(data.cols["chu"][row]),
                                           "xa": int(data.cols["xa"][row])})
        pipe.execute()
        if lo % 100_000 == 0:
            print("nạp", lo, f"{clock() - t:.1f}s", file=sys.stderr, flush=True)
    secs = clock() - t
    save_section("load", dict(rows=data.n, seconds=round(secs, 1), rows_per_s=round(data.n / secs),
                              used_memory_mb=mem_mb(r), redis_version=r.info("server")["redis_version"],
                              ping_ms=ping_ms(r), quick=quick))


def step_index(data, kind, quick):
    r = client()
    if r.dbsize() < data.n:
        raise SystemExit("chưa nạp dữ liệu (chạy bước load)")
    for name in (b"flat", b"hnsw"):
        try:
            r.execute_command("FT.DROPINDEX", name)
        except redis.ResponseError:
            pass
    base_mem = mem_mb(r)
    if kind == "flat":
        extra = ("FLAT", "6", "TYPE", "FLOAT32", "DIM", str(data.dim), "DISTANCE_METRIC", "IP")
    else:
        extra = ("HNSW", "12", "TYPE", "FLOAT32", "DIM", str(data.dim), "DISTANCE_METRIC", "IP", "M", "16",
                 "EF_CONSTRUCTION", "200", "EF_RUNTIME", "100")
    t = clock()
    r.execute_command(*schema(kind, extra))
    build_s, info = wait_indexed(r, kind)
    out = dict(build_s=round(build_s, 1), index_extra_mb=round(mem_mb(r) - base_mem, 1), ping_ms=ping_ms(r),
               workers=str(r.config_get("search-workers")), quick=quick)
    blobs = [q.tobytes() for q in data.queries]
    knn(r, kind, blobs[0], {})                      # khởi động
    efs = [None] if kind == "flat" else [10, 50, 100, 200, 400]
    out["plans"] = []
    for name, ranges in PLANS:
        row = dict(filter=name)
        for ef in efs:
            extra_q = "" if ef is None else f"EF_RUNTIME {ef}"
            key = "result" if ef is None else f"ef{ef}"
            if kind == "hnsw" and ranges and ef not in (50, 200):
                continue                             # lọc: chỉ thử hai mức EF để bớt thời gian
            row[key] = timed_plan(r, kind, data, blobs, ranges, extra_q, 1 if kind == "hnsw" else REPS)
        out["plans"].append(row)
        print(row, file=sys.stderr, flush=True)
    sec = 3 if quick else 6
    out["concurrent_unfiltered"] = [concurrent(kind, blobs, {}, "" if kind == "flat" else "EF_RUNTIME 100", c, sec)
                                    for c in (1, 2, 4, 8, 16)]
    save_section(kind, out)
    r.execute_command("FT.DROPINDEX", kind)


def step_synvec(data, quick):
    import synvec_paths as sp  # noqa: F401, PLC0415
    from synbit.cuda import Gpu  # noqa: PLC0415
    gpu = Gpu(0)
    engine = cp.Engine(gpu, data.base, data.scale)
    f = flt.Filtered(engine, data.cols)
    parts = f.make_partitions()
    for q in data.queries[:4]:
        engine.top(q, None)
    out = dict(gpu=gpu.name, plans=[])
    try:
        n, vec_all = engine.n_full, np.arange(engine.n_full)
        for name, ranges in PLANS:
            row = dict(filter=name)
            engine.use_full()
            if not ranges:
                fn = lambda q: engine.top(q, None)[0]                      # noqa: E731
            else:
                fn = lambda q, rg=ranges: f.pre(q, rg, f.dev, n, vec_all)  # noqa: E731
            ts, rec = [], []
            want = [data.truth(j, ranges) for j in range(len(data.queries))]   # ngoài vòng đo giờ
            for _ in range(REPS):
                for j, q in enumerate(data.queries):
                    t = clock()
                    found = fn(q)
                    ts.append(clock() - t)
                    rec.append(recall(found, want[j]))
            row["pre"] = dict(latency_ms=pct(ts), recall_at_10=round(float(np.mean(rec)), 4),
                              recall_min=round(float(np.min(rec)), 3))
            if "loai" in ranges and ranges["loai"][0] == ranges["loai"][1] and flt.TARGET <= \
                    -(-int(np.sum(data.cols["loai"] == ranges["loai"][0])) // flt.speed.GROUP):
                col, vec_row, dev = parts[ranges["loai"][0]]
                engine.use_compact(col, vec_row)
                ts, rec = [], []
                for _ in range(REPS):
                    for j, q in enumerate(data.queries):
                        t = clock()
                        found = f.pre(q, ranges, dev, len(vec_row), vec_row)
                        ts.append(clock() - t)
                        rec.append(recall(found, want[j]))
                engine.use_full()
                row["part"] = dict(latency_ms=pct(ts), recall_at_10=round(float(np.mean(rec)), 4),
                                   recall_min=round(float(np.min(rec)), 3))
            out["plans"].append(row)
            print(row, file=sys.stderr, flush=True)
        # hỏi thưa: nghỉ giữa các câu (card hạ xung nhịp lúc rảnh) so với hỏi liên tiếp
        engine.use_full()
        qs = data.queries
        for pause in (0.0, 0.05, 0.2, 1.0):
            ts = []
            for _ in range(2 if pause >= 1.0 else REPS):
                for q in qs[:8] if pause >= 1.0 else qs:
                    time.sleep(pause)
                    t = clock()
                    engine.top(q, None)
                    ts.append(clock() - t)
            out.setdefault("pause_between_queries", []).append(dict(pause_s=pause, latency_ms=pct(ts)))
            print(out["pause_between_queries"][-1], file=sys.stderr, flush=True)
        # giữ card "nóng": một luồng nền quét 1 câu mỗi `period` giây để card không hạ xung nhịp
        ctx = cp.cv_ctx(engine)
        lock = threading.Lock()
        out["heartbeat"] = []
        for period in (0.05, 0.1):
            stop = threading.Event()

            def beat():
                engine.gpu._ck(engine.gpu.cu.cuCtxSetCurrent(ctx))
                while not stop.wait(period):
                    with lock:
                        engine.search.score(qs[0][None])
                        engine.gpu.sync()
            th = threading.Thread(target=beat)
            th.start()
            for pause in (0.2, 1.0):
                ts = []
                for q in (qs[:8] if pause >= 1.0 else qs):
                    time.sleep(pause)
                    t = clock()
                    with lock:
                        engine.top(q, None)
                    ts.append(clock() - t)
                out["heartbeat"].append(dict(beat_period_s=period, pause_s=pause, latency_ms=pct(ts)))
                print(out["heartbeat"][-1], file=sys.stderr, flush=True)
            stop.set()
            th.join()
    finally:
        for col, _, dev in parts.values():
            col.free()
            for b in dev:
                b.free()
        f.close()
        engine.close()
    save_section("synvec", out)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=["load", "flat", "hnsw", "synvec"])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    global OUT
    if args.quick:
        OUT = HERE / "results_redis_quick.json"
    print("dữ liệu và đáp án chính xác...", file=sys.stderr, flush=True)
    data = Data(args.quick)
    meta = dict(os=platform.platform(), python=platform.python_version(), numpy=np.__version__,
                redis_py=redis.__version__, n=data.n, dim=data.dim, queries=len(data.queries), reps=REPS,
                seed=flt.SEED, k=K)
    save_section("meta", meta)
    {"load": lambda: step_load(data, args.quick),
     "flat": lambda: step_index(data, "flat", args.quick),
     "hnsw": lambda: step_index(data, "hnsw", args.quick),
     "synvec": lambda: step_synvec(data, args.quick)}[args.step]()
    print(json.dumps(load_results().get(args.step, {}), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
