"""Tìm vector có lọc theo cột (dữ liệu bảng có cấu trúc) trên chỉ mục 8 bit trong card.

Mỗi hàng có một vector (Cohere 768 chiều) và 4 cột số nguyên. Một bộ lọc là các khoảng [lo, hi]
trên các cột, nối bằng "và". Ba cách tìm 10 hàng gần nhất trong các hàng thoả bộ lọc:
  post - tìm không lọc, bỏ hàng không thoả rồi lấy thêm ứng viên cho đến đủ 50 (như bài dọn chỉ mục).
  pre  - sau khi chấm điểm, nhân lọc trên card đặt điểm thấp nhất cho hàng không thoả, rồi lấy 50 cao nhất.
  part - tách sẵn mỗi giá trị cột "loai" thành một cột vector riêng trên card; bộ lọc có loai = x chỉ
         quét phần x (các khoảng còn lại vẫn lọc bằng nhân lọc).
Kết quả mỗi cách được đối chiếu với NumPy độc lập (tính điểm int8 mọi hàng, lọc bằng so sánh thường).
pre và part phải đúng từng mã; post được đếm số câu khác NumPy (nó có thể thiếu khi bộ lọc quá hẹp).

Cột bảng là dữ liệu tổng hợp có hạt giống cố định (không có trong bộ Cohere):
  loai: 0..31, xác suất tỉ lệ 1/(k+1)   nam: 2000..2025 đều   chu: 0..999 đều
  xa:   0 cho các hàng nằm trong 100 láng giềng gần nhất của một câu hỏi bất kỳ, còn lại 1
        (bộ lọc xa=1 cố ý loại đúng các hàng gần câu hỏi nhất; trường hợp xấu nhất cho cách post).

Chạy: python filtered.py [--quick]
JSON ra stdout, tiến độ ra stderr.
"""
import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synvec_paths  # noqa: E402,F401  (thêm SynBit vào đường dẫn)
import compaction as cp  # noqa: E402
import concurrent_vectors as cv  # noqa: E402
from experiments.quant_1m import speed  # noqa: E402
from synbit import rust_core  # noqa: E402
from synbit.backends import Runner  # noqa: E402
from synbit.cuda import Gpu  # noqa: E402

TARGET = cp.TARGET
NAMES = ("loai", "nam", "chu", "xa")
LOWEST = -2147483647
OPEN = (-1, 2**30)         # khoảng không giới hạn (mọi cột đều >= 0)
SEED = 2026
KEEP = """def keep(t: index, sc: i32s, a: i32s, b: i32s, c: i32s, d: i32s, lo0: i32, hi0: i32, lo1: i32, hi1: i32,
         lo2: i32, hi2: i32, lo3: i32, hi3: i32) -> None:
    bad = 0
    if a[t] < lo0:
        bad = 1
    if a[t] > hi0:
        bad = 1
    if b[t] < lo1:
        bad = 1
    if b[t] > hi1:
        bad = 1
    if c[t] < lo2:
        bad = 1
    if c[t] > hi2:
        bad = 1
    if d[t] < lo3:
        bad = 1
    if d[t] > hi3:
        bad = 1
    if bad == 1:
        sc[t] = -2147483647
"""
PLANS = [
    ("loai = 0", {"loai": (0, 0)}),
    ("loai = 31", {"loai": (31, 31)}),
    ("nam từ 2013", {"nam": (2013, 2025)}),
    ("nam 2020-2025 và loai 0-3", {"nam": (2020, 2025), "loai": (0, 3)}),
    ("chu = 7", {"chu": (7, 7)}),
    ("loai = 31, nam = 2025, chu < 100", {"loai": (31, 31), "nam": (2025, 2025), "chu": (0, 99)}),
    ("xa = 1 (loại các láng giềng gần)", {"xa": (1, 1)}),
    ("không hàng nào (chu = 1000)", {"chu": (1000, 1000)}),
]


def make_columns(n, ref, nq, near):
    rng = np.random.default_rng(SEED)
    p = 1.0 / np.arange(1, 33)
    cols = {"loai": rng.choice(32, size=n, p=p / p.sum()).astype(np.int32),
            "nam": rng.integers(2000, 2026, n).astype(np.int32),
            "chu": rng.integers(0, 1000, n).astype(np.int32),
            "xa": np.ones(n, np.int32)}
    for j in range(nq):
        cols["xa"][ref.neighbors(j, near)] = 0
    return cols


def host_mask(cols, ranges):
    mask = np.ones(len(cols["loai"]), bool)
    for name, (lo, hi) in ranges.items():
        mask &= (cols[name] >= lo) & (cols[name] <= hi)
    return mask


def bounds(ranges):
    flat = []
    for name in NAMES:
        flat += list(ranges.get(name, OPEN))
    return flat


class Filtered:
    def __init__(self, engine, cols):
        self.engine, self.gpu, self.base = engine, engine.gpu, engine.base
        self.cols = cols
        self.keep = Runner(self.gpu, rust_core.compile_source(KEEP))
        self.dev = [self.upload(cols[name]) for name in NAMES]

    def upload(self, column):
        buf = self.gpu.alloc(4 * len(column))
        buf.upload(np.ascontiguousarray(column).view(np.uint32))
        return buf

    def mask(self, n, dev, ranges):
        s = self.engine.search
        s.run(self.keep, n, s.d_dummy, bounds(ranges),
              [(s.d_scores, n)] + [(buf, n) for buf in dev])

    def passes(self, rows, ranges):
        ok = np.ones(len(rows), bool)
        for name, (lo, hi) in ranges.items():
            ok &= (self.cols[name][rows] >= lo) & (self.cols[name][rows] <= hi)
        return ok

    def rerank(self, rows, q):
        rows = np.sort(rows)
        if not len(rows):
            return rows
        score = self.base[rows] @ q
        return rows[np.lexsort((rows, -score))[:speed.K]]

    def post(self, q, mask):
        ids, pool, rounds, _ = self.engine.top(q, mask)
        return ids, pool, rounds

    def pre(self, q, ranges, dev, n, vec_row):
        s = self.engine.search
        s.score(q[None])
        self.mask(n, dev, ranges)
        cand = s.candidates(TARGET)[0]
        rows = vec_row[cand]
        return self.rerank(rows[self.passes(rows, ranges)], q)

    def make_partitions(self):
        """Mỗi giá trị loai -> (cột vector, vec_row, 4 cột bảng) riêng."""
        e = self.engine
        parts = {}
        for c in np.unique(self.cols["loai"]):
            keep = np.flatnonzero(self.cols["loai"] == c).astype(np.int32)
            m = len(keep)
            col = self.gpu.alloc(4 * e.store.words * m)
            e.rows_buf.upload(keep.view(np.uint32))
            e.search.run(e.packer, e.store.words * m, e.dummy, [e.n_full, m],
                         [(e.full, e.store.words * e.n_full), (col, e.store.words * m), (e.rows_buf, m)])
            dev = []
            for src in self.dev:
                out = self.gpu.alloc(4 * m)
                e.search.run(e.packer, m, e.dummy, [e.n_full, m], [(src, e.n_full), (out, m), (e.rows_buf, m)])
                dev.append(out)
            self.gpu.sync()
            parts[int(c)] = (col, keep.astype(np.int64), dev)
        return parts

    def close(self):
        self.keep.close()
        for buf in self.dev:
            buf.free()


def expected(ref, base, queries, cols, j, ranges):
    rows = np.flatnonzero(host_mask(cols, ranges))
    if not len(rows):
        return rows
    vals = ref.scores[j, rows]
    cand = rows[np.lexsort((rows, -vals))[:TARGET]]
    score = base[np.sort(cand)] @ queries[j]
    cand = np.sort(cand)
    return cand[np.lexsort((cand, -score))[:speed.K]]


def timed(fn, queries, reps):
    times, found = [], {}
    for _ in range(reps):
        for j, q in enumerate(queries):
            t = clock()
            found[j] = fn(q)
            times.append(clock() - t)
    return times, found


def run_plan(f, ref, queries, name, ranges, reps, parts):
    e, cols, n = f.engine, f.cols, f.engine.n_full
    want = {j: expected(ref, f.base, queries, cols, j, ranges) for j in range(len(queries))}
    t = clock()
    mask = host_mask(cols, ranges)
    mask_ms = (clock() - t) * 1000
    row = dict(filter=name, passing=int(mask.sum()), selectivity=round(float(mask.mean()), 6),
               host_mask_ms=round(mask_ms, 2))
    e.use_full()
    stats = {}

    def post(q):
        ids, pool, rounds = f.post(q, mask)
        stats.setdefault("pool", []).append(pool)
        stats.setdefault("rounds", []).append(rounds)
        return ids

    times, found = timed(post, queries, reps)
    row["post"] = dict(latency_ms=cp.pct(times), mean_pool=round(float(np.mean(stats["pool"])), 1),
                       max_pool=int(np.max(stats["pool"])), mean_rounds=round(float(np.mean(stats["rounds"])), 2),
                       same_as_numpy=sum(np.array_equal(found[j], want[j]) for j in found), queries=len(found))
    vec_all = np.arange(n)
    times, found = timed(lambda q: f.pre(q, ranges, f.dev, n, vec_all), queries, reps)
    for j in found:
        np.testing.assert_array_equal(found[j], want[j], err_msg=f"pre, {name}, câu {j}")
    row["pre"] = dict(latency_ms=cp.pct(times), same_as_numpy=len(found), queries=len(found))
    if "loai" in ranges and ranges["loai"][0] == ranges["loai"][1] and parts is not None:
        col, vec_row, dev = parts[ranges["loai"][0]]
        blocks = -(-len(vec_row) // speed.GROUP)
        if blocks >= TARGET:
            e.use_compact(col, vec_row)
            times, found = timed(lambda q: f.pre(q, ranges, dev, len(vec_row), vec_row), queries, reps)
            e.use_full()
            for j in found:
                np.testing.assert_array_equal(found[j], want[j], err_msg=f"part, {name}, câu {j}")
            row["part"] = dict(latency_ms=cp.pct(times), rows=len(vec_row), same_as_numpy=len(found),
                               queries=len(found))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=synvec_paths.DATA)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")      # tên bộ lọc có chữ có dấu
    base = np.load(args.data / "base.npy", mmap_mode="r")
    queries = np.load(args.data / "queries.npy")[:32]
    reps, near = 3, 100
    if args.quick:
        base, queries, reps = base[:65536], queries[:8], 1
    n, dim = base.shape
    cv.require(dim * 127**2 < 2**24 and dim % 4 == 0 and base.dtype == np.float32
               and n * (dim // 4) < 2**31, "Dữ liệu ngoài miền thử")
    sample = base[::max(1, n // 100_000)]
    scale = float(np.quantile(np.abs(sample), 0.999))
    gpu = Gpu(args.gpu)
    print("NumPy...", file=sys.stderr, flush=True)
    ref = cp.Reference(base, queries, scale)
    cols = make_columns(n, ref, len(queries), near)
    engine = cp.Engine(gpu, base, scale)
    f = Filtered(engine, cols)
    for q in queries[:4]:
        engine.top(q, None)
    t = clock()
    parts = f.make_partitions()
    part_s = clock() - t
    print(f"{len(parts)} phần, {part_s:.2f} s", file=sys.stderr, flush=True)
    result = dict(gpu=gpu.name, os=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, n=n, dim=dim, queries=len(queries), reps=reps, seed=SEED, target=TARGET,
                  percentiles=[50, 95, 99, 100], partitions=len(parts), partition_build_s=round(part_s, 3),
                  partition_bytes=int(sum(p[0].nbytes for p in parts.values())), plans=[])
    try:
        times, _ = timed(lambda q: engine.top(q, None)[0], queries, reps)
        result["unfiltered_ms"] = cp.pct(times)
        print("không lọc", result["unfiltered_ms"], file=sys.stderr, flush=True)
        for name, ranges in PLANS:
            row = run_plan(f, ref, queries, name, ranges, reps, parts)
            result["plans"].append(row)
            print(row, file=sys.stderr, flush=True)
    finally:
        for col, _, dev in parts.values():
            col.free()
            for buf in dev:
                buf.free()
        f.close()
        engine.close()
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
