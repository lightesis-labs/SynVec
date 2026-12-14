"""Dọn chỉ mục 8 bit trên card sau nhiều lần xoá: số ứng viên cần lấy, chi phí quét hàng chết, chi phí dọn.

Với từng kiểu xoá (ngẫu nhiên hoặc xoá đúng các hàng láng giềng của câu hỏi):
  1. Tìm trên chỉ mục chưa dọn: lấy 64 ứng viên, nếu chưa đủ 50 hàng sống thì tăng số ứng viên rồi
     lấy lại; cắt đúng 50 sống đầu, chấm lại 10. Kết quả phải GIỐNG HỆT chỉ mục chỉ có hàng sống.
  2. Dọn: gom các hàng sống sang vùng mới liền nhau trên card (nhân gom), đổi sang vùng mới.
  3. Tìm lại trên chỉ mục đã dọn, so với NumPy độc lập chỉ trên các hàng sống.
Phần cuối: dọn trong lúc 4 agent đang tìm, đo độ trễ và kiểm kết quả từng câu.

Chạy: python compaction.py [--quick]
JSON ra stdout, tiến độ ra stderr.
"""
import argparse
import copy
import json
import platform
import sys
import threading
from pathlib import Path
from time import perf_counter as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synvec_paths  # noqa: E402,F401  (thêm SynBit vào đường dẫn)
sys.path.insert(0, str(HERE))
import concurrent_vectors as cv  # noqa: E402
from experiments.quant_1m import recall, speed  # noqa: E402
from synbit import rust_core  # noqa: E402
from synbit.backends import Runner  # noqa: E402
from synbit.cuda import Gpu  # noqa: E402

TARGET = 50       # số ứng viên sống đưa vào chấm lại
START = 64        # số ứng viên lấy ở lần đầu
PACK = """def pack(t: index, src: u32s, dst: u32s, rows: i32s, n_src: i32, m: i32) -> None:
    w = t // m
    i = t % m
    dst[w * m + i] = src[w * n_src + rows[i]]
"""


def pct(values):
    return [round(float(x * 1000), 3) for x in np.percentile(values, [50, 95, 99, 100])]


class Engine:
    """Một cột 8 bit trên card + bộ quét một câu; có thể trỏ sang cột đã dọn."""

    def __init__(self, gpu, base, scale):
        self.gpu, self.base, self.scale = gpu, base, scale
        self.store = speed.Store(gpu, "int8", base, None, scale)
        self.full = self.store.d_col
        self.n_full = self.store.n
        self.view = copy.copy(self.store)          # cùng mã nén, d_col và n đổi theo cột đang dùng
        self.search = speed.Search(gpu, self.view, "synbit", 1)
        self.packer = Runner(gpu, rust_core.compile_source(PACK))
        self.dummy = gpu.alloc(4 * self.store.words * self.n_full)
        self.rows_buf = gpu.alloc(4 * self.n_full)
        self.compact = None
        self.vec_row = np.arange(self.n_full)       # hàng gốc của từng vị trí trong cột đang dùng
        self.alive = np.ones(self.n_full, bool)
        self.use_full()

    def use_full(self):
        self.view.d_col, self.view.n = self.full, self.n_full
        self.vec_row = np.arange(self.n_full)
        self.search.blocks = -(-self.n_full // speed.GROUP)

    def pack(self, alive):
        """Gom hàng sống sang cột mới. Trả (cột mới, vec_row mới, giây)."""
        start = clock()
        keep = np.flatnonzero(alive).astype(np.int32)
        m = len(keep)
        col = self.gpu.alloc(4 * self.store.words * m)
        self.rows_buf.upload(keep.view(np.uint32))
        self.search.run(self.packer, self.store.words * m, self.dummy, [self.n_full, m],
                        [(self.full, self.store.words * self.n_full), (col, self.store.words * m),
                         (self.rows_buf, m)])
        self.gpu.sync()
        return col, keep.astype(np.int64), clock() - start

    def use_compact(self, col, vec_row):
        self.view.d_col, self.view.n = col, len(vec_row)
        self.vec_row = vec_row
        self.search.blocks = -(-len(vec_row) // speed.GROUP)

    def top(self, q, alive=None):
        """10 hàng gốc gần nhất. alive=None: cột đã dọn (không có hàng chết)."""
        s = self.search
        s.score(q[None])
        pool, rounds = START, 1
        while True:
            pool = min(pool, s.blocks)               # candidates() chọn tối đa mỗi khối một nhóm
            cand = s.candidates(pool)[0]
            live = cand if alive is None else cand[alive[cand]]
            if len(live) >= TARGET or pool >= s.blocks:
                break
            # ước lượng lại số cần lấy theo tỷ lệ sống vừa thấy, tối thiểu gấp đôi
            # nếu chưa thấy hàng sống nào thì gấp 4 (đoán theo tỷ lệ sẽ vọt quá xa), còn lại theo tỷ lệ sống
            pool = pool * 4 if not len(live) else max(pool * 2, int(TARGET * len(cand) / len(live) * 1.25))
            rounds += 1
        live = live[:TARGET]                       # cand đã xếp theo điểm giảm dần, hoà: id nhỏ trước
        ids = np.sort(live)
        rows = self.vec_row[ids]
        score = self.base[rows] @ q
        return rows[np.lexsort((rows, -score))[:speed.K]], pool, rounds, len(cand) - len(live)

    def close(self):
        for obj in (self.search, self.packer):
            obj.close()
        for buf in (self.dummy, self.rows_buf, self.full):
            buf.free()


class Reference:
    """NumPy độc lập: điểm int8 của mọi hàng cho từng câu, tính một lần."""

    def __init__(self, base, queries, scale):
        self.base, self.queries = base, queries
        q = recall.int8_global(queries, scale)
        self.scores = np.empty((len(q), len(base)), np.float32)
        for lo in range(0, len(base), 100_000):
            self.scores[:, lo:lo + 100_000] = q @ recall.int8_global(base[lo:lo + 100_000], scale).T

    def expected(self, j, alive):
        rows = np.flatnonzero(alive)
        vals = self.scores[j, rows]
        threshold = np.partition(vals, -TARGET)[-TARGET]
        pick = np.flatnonzero(vals >= threshold)
        ids = rows[pick]
        cand = ids[np.lexsort((ids, -vals[pick]))[:TARGET]]
        return recall.rerank(cand[None], self.queries[j:j + 1], self.base.__getitem__, TARGET)[0]

    def neighbors(self, j, k):
        return np.argsort(-self.scores[j], kind="stable")[:k]


def make_alive(kind, amount, ref, n, nq, seed):
    alive = np.ones(n, bool)
    if kind == "random":
        alive[np.random.default_rng(seed).permutation(n)[:int(n * amount)]] = False
    else:
        for j in range(nq):
            alive[ref.neighbors(j, amount)] = False
    return alive


def run_queries(engine, queries, alive, reps):
    times, pools, rounds, dropped, found = [], [], [], [], {}
    for r in range(reps):
        for j, q in enumerate(queries):
            t = clock()
            ids, pool, rnd, drop = engine.top(q, alive)
            times.append(clock() - t)
            pools.append(pool)
            rounds.append(rnd)
            dropped.append(drop)
            found[j] = ids
    return times, pools, rounds, dropped, found


def config(engine, ref, queries, kind, amount, reps, seed):
    n = engine.n_full
    alive = make_alive(kind, amount, ref, n, len(queries), seed)
    expected = {j: ref.expected(j, alive) for j in range(len(queries))}
    engine.alive = alive
    engine.vec_row = np.arange(n)
    engine.use_full()
    # Mốc: 64 ứng viên cố định có đủ 50 / 10 hàng sống không.
    short50 = short10 = 0
    for j, q in enumerate(queries):
        engine.search.score(q[None])
        cand = engine.search.candidates(START)[0]
        live = int(alive[cand].sum())
        short50 += live < TARGET
        short10 += live < speed.K
    times, pools, rounds, dropped, found = run_queries(engine, queries, alive, reps)
    for j, ids in found.items():
        np.testing.assert_array_equal(ids, expected[j], err_msg=f"Chưa dọn, câu {j}")
    before = dict(latency_ms=pct(times), mean_pool=round(float(np.mean(pools)), 1),
                  max_pool=int(np.max(pools)), mean_rounds=round(float(np.mean(rounds)), 2),
                  fixed64_short50=short50, fixed64_short10=short10)
    col, vec_row, seconds = engine.pack(alive)
    engine.use_compact(col, vec_row)
    engine.alive = None
    times2, _, _, _, found2 = run_queries(engine, queries, None, reps)
    for j, ids in found2.items():
        np.testing.assert_array_equal(ids, expected[j], err_msg=f"Đã dọn, câu {j}")
    after = dict(latency_ms=pct(times2), bytes=int(col.nbytes))
    # Dựng lại cột từ vector gốc (kho bền) thay vì gom trên card, để so thời gian.
    start = clock()
    rebuilt = speed.Store(engine.gpu, "int8", engine.base[np.flatnonzero(alive)], None, engine.scale)
    rebuild_s = clock() - start
    rebuilt.d_col.free()
    col.free()
    engine.use_full()
    return dict(kind=kind, amount=amount, dead=int((~alive).sum()), dead_fraction=round(float((~alive).mean()), 5),
                before=before, after=after, pack_s=round(seconds, 4), rebuild_from_vectors_s=round(rebuild_s, 3),
                queries=len(queries) * reps)


def during(engine, ref, queries, agents, duration, kind, amount, seed):
    """Dọn trong lúc agent tìm. Mọi kết quả phải đúng như chỉ mục chỉ có hàng sống."""
    n = engine.n_full
    alive = make_alive(kind, amount, ref, n, len(queries), seed)
    expected = {j: ref.expected(j, alive) for j in range(len(queries))}
    engine.alive, engine.vec_row = alive, np.arange(n)
    engine.use_full()
    gpu, ctx = engine.gpu, cv_ctx(engine)
    lock = threading.Lock()
    stop = threading.Event()
    results, errors, marks = [], [], {}

    def bind():
        gpu._ck(gpu.cu.cuCtxSetCurrent(ctx))

    def agent(a):
        try:
            bind()
            i = 0
            while not stop.is_set():
                j = (a * 5 + i) % len(queries)
                i += 1
                begin = clock()
                with lock:
                    ids = engine.top(queries[j], engine.alive)[0]
                results.append((j, ids, begin, clock()))
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            stop.set()

    threads = [threading.Thread(target=agent, args=(a,)) for a in range(agents)]
    for t in threads:
        t.start()
    stop.wait(duration / 3)
    # Chuẩn bị cột mới ngoài khoá (chạy chồng với các lượt quét), chỉ đổi con trỏ trong khoá.
    marks["start"] = clock()
    col, vec_row, seconds = engine.pack(alive)
    marks["packed"] = clock()
    with lock:
        old_n = engine.n_full
        engine.use_compact(col, vec_row)
        engine.alive = None
    marks["swapped"] = clock()
    stop.wait(duration * 2 / 3)
    stop.set()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    for j, ids, _, _ in results:
        np.testing.assert_array_equal(ids, expected[j], err_msg=f"Trong lúc dọn, câu {j}")
    lat = [e - b for _, _, b, e in results]
    during_pack = [e - b for _, _, b, e in results if b < marks["packed"] and e > marks["start"]]
    base_lat = [e - b for _, _, b, e in results if e < marks["start"]]
    after_lat = [e - b for _, _, b, e in results if b > marks["swapped"]]
    out = dict(kind=kind, amount=amount, agents=agents, queries=len(results), pack_s=round(seconds, 4),
               pack_wall_s=round(marks["packed"] - marks["start"], 4),
               swap_wait_ms=round((marks["swapped"] - marks["packed"]) * 1000, 3),
               before_ms=pct(base_lat) if base_lat else None,
               overlapping_ms=pct(during_pack) if during_pack else None, overlapping=len(during_pack),
               after_ms=pct(after_lat) if after_lat else None, all_ms=pct(lat), rows_before=old_n, rows_after=len(vec_row))
    col.free()
    engine.use_full()
    return out


def cv_ctx(engine):
    import ctypes as C
    ctx = C.c_void_p()
    engine.gpu._ck(engine.gpu.cu.cuCtxGetCurrent(C.byref(ctx)))
    return ctx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=synvec_paths.DATA)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    base = np.load(args.data / "base.npy", mmap_mode="r")
    queries = np.load(args.data / "queries.npy")[:32]
    plans = [("random", 0.1), ("random", 0.25), ("random", 0.5), ("random", 0.75),
             ("neighbors", 30), ("neighbors", 100), ("neighbors", 300)]
    reps, duration = 3, 6.0
    if args.quick:
        base, queries = base[:65536], queries[:8]
        plans = [("random", 0.5), ("neighbors", 100)]
        reps, duration = 1, 1.5
    n, dim = base.shape
    cv.require(dim * 127**2 < 2**24 and dim % 4 == 0 and base.dtype == np.float32
               and n * (dim // 4) < 2**31, "Dữ liệu ngoài miền thử")
    sample = base[::max(1, n // 100_000)]
    scale = float(np.quantile(np.abs(sample), 0.999))
    gpu = Gpu(args.gpu)
    print("NumPy...", file=sys.stderr, flush=True)
    ref = Reference(base, queries, scale)
    engine = Engine(gpu, base, scale)
    for q in queries[:4]:
        engine.top(q, engine.alive)
    result = dict(gpu=gpu.name, os=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, n=n, dim=dim, queries=len(queries), target=TARGET, start_pool=START,
                  percentiles=[50, 95, 99, 100], configs=[], during=[])
    try:
        for seed, (kind, amount) in enumerate(plans):
            row = config(engine, ref, queries, kind, amount, reps, seed)
            result["configs"].append(row)
            print(row, file=sys.stderr, flush=True)
        for seed, (kind, amount) in enumerate([plans[min(2, len(plans) - 1)], plans[-1]], 100):
            row = during(engine, ref, queries, 4, duration, kind, amount, seed)
            result["during"].append(row)
            print(row, file=sys.stderr, flush=True)
    finally:
        engine.close()
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
