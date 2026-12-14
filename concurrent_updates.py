"""Sửa và xoá bản ghi trong lúc nhiều agent cùng tìm trên chỉ mục 8 bit trên card.

Hai phần:
  inplace - NHẮC LẠI RỦI RO: ghi đè tại chỗ các cột đã nén trong lúc quét. Đếm số hàng có điểm
            không phải điểm của bản cũ cũng không phải của bản mới (vector nửa cũ nửa mới).
  cow     - cách dùng thật: "sửa" = thêm bản mới vào cuối + đánh dấu bản cũ đã bỏ; "xoá" = đánh dấu.
            Đánh dấu có số phiên bản; mỗi câu hỏi chốt (số hàng, phiên bản) lúc bắt đầu, lấy 64 ứng
            viên, bỏ hàng đã đánh dấu rồi chấm lại 10. Mỗi kết quả đối chiếu NumPy độc lập.

Chạy: python concurrent_updates.py [--quick]
JSON ra stdout, tiến độ ra stderr. Tái dùng LiveSearch của concurrent_vectors.py.
"""
import argparse
import json
import platform
import sqlite3
import sys
import tempfile
import threading
from contextlib import closing
from pathlib import Path
from time import perf_counter as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synvec_paths  # noqa: E402,F401  (thêm SynBit vào đường dẫn)
sys.path.insert(0, str(HERE))
import concurrent_vectors as cv  # noqa: E402
from experiments.quant_1m import recall, speed  # noqa: E402
from synbit.cuda import Gpu  # noqa: E402

POOL = 64                 # số ứng viên lấy trước khi bỏ hàng đã đánh dấu
INSERTS, UPDATES, DELETES = 32, 16, 16
ALIVE = np.iinfo(np.int32).max


def pct(values):
    return [round(float(x * 1000), 3) for x in np.percentile(values, [50, 95, 99, 100])]


def inplace(index, base, first, duration):
    """Ghi đè luân phiên 64 hàng bằng hai bộ vector X, Y trong lúc quét; đếm điểm không thuộc {X, Y}."""
    gpu = index.gpu
    count = 64
    xs, ys = base[first + 1000:first + 1000 + count], base[first + 2000:first + 2000 + count]
    q = np.array(base[first + 3000], np.float32)
    qi = index.s.int8(q).astype(np.int64)
    ok = [{int(index.s.int8(v).astype(np.int64) @ qi) for v in pair} for pair in zip(xs, ys)]
    index.append(first, xs)
    gpu.sync()
    stop = threading.Event()
    writes = [0]

    def write():
        gpu._ck(gpu.cu.cuCtxSetCurrent(index.ctx))
        flip = False
        while not stop.is_set():
            index.append(first, ys if flip else xs)
            flip = not flip
            writes[0] += 1

    thread = threading.Thread(target=write)
    thread.start()
    scans = torn_scans = torn_rows = 0
    start = clock()
    index.s.n = first + count
    index.blocks = -(-index.s.n // speed.GROUP)
    while clock() - start < duration:
        index.score(q[None])
        got = index.d_scores.download(index.s.n, np.int32)[first:first + count]
        bad = sum(int(got[r]) not in ok[r] for r in range(count))
        scans += 1
        torn_scans += bad > 0
        torn_rows += bad
    stop.set()
    thread.join()
    return dict(seconds=duration, scans=scans, overwrites=writes[0], torn_scans=torn_scans,
               torn_rows=torn_rows, rows_per_scan=count)


class Live:
    """Phiên bản công bố + đánh dấu bỏ. dead_at[slot] = phiên bản bắt đầu bỏ (ALIVE = còn)."""

    def __init__(self, total, first):
        self.lock = threading.Lock()
        self.visible, self.version = first, 0
        self.dead_at = np.full(total, ALIVE, np.int32)

    def snapshot(self):
        with self.lock:
            return self.visible, self.version


class Reference:
    """NumPy độc lập: 64 ứng viên theo điểm int8 trên [0, n) (hoà: id nhỏ trước), bỏ hàng đã
    đánh dấu ở phiên bản v, chấm lại bằng float32, lấy 10."""

    def __init__(self, base, queries, first, scale, total_slots):
        self.base, self.first, self.queries = base, first, queries
        q = recall.int8_global(queries, scale)

        def scores(lo, hi):
            return q @ recall.int8_global(base[lo:hi], scale).T

        self.ids, self.values = recall.top(scores, first, len(q), POOL)
        self.tail = scores(first, first + total_slots)

    def pool(self, j, n):
        vals = np.r_[self.values[j], self.tail[j, :n - self.first]]
        threshold = np.partition(vals, -POOL)[-POOL]
        pick = np.flatnonzero(vals >= threshold)
        ids = np.r_[self.ids[j], np.arange(self.first, n)][pick]
        return ids[np.lexsort((ids, -vals[pick]))[:POOL]]

    def check(self, j, n, v, dead_at, found):
        cand = self.pool(j, n)
        live = cand[dead_at[cand] > v]
        expected = recall.rerank(live[None], self.queries[j:j + 1], self.base.__getitem__, len(live))[0]
        np.testing.assert_array_equal(found, expected, err_msg=f"Câu {j}, n={n}, v={v}")
        return len(cand) - len(live), len(live)


def find_live(index, base, q, n, v, dead_at):
    """Trả (10 mã, số ứng viên bị bỏ, số ứng viên còn lại)."""
    index.s.n = n
    index.blocks = -(-n // speed.GROUP)
    index.score(q[None])
    cand = index.candidates(POOL)[0]
    live = cand[dead_at[cand] > v]
    ids = np.sort(live)
    score = base[ids] @ q
    return ids[np.lexsort((ids, -score))[:speed.K]], len(cand) - len(live), len(live)


def cow(index, base, queries, first, scale, agents, rows, ops, duration, seed):
    n_total = len(base)
    per_batch = INSERTS + UPDATES
    batches = rows // per_batch
    ref = Reference(base, queries, first, scale, rows)
    live = Live(n_total, first)
    gpu, ctx = index.gpu, index.ctx

    def bind():
        gpu._ck(gpu.cu.cuCtxSetCurrent(ctx))

    bind()
    blank = np.zeros_like(base[:512])
    for lo in range(first, n_total, len(blank)):
        index.append(lo, blank[:min(len(blank), n_total - lo)])
    for q in queries[:8]:
        index.find(base, q, first)

    rng = np.random.default_rng(seed)
    # Hàng đầu bảng xếp hạng của chính các câu hỏi bị xoá trước, để bộ lọc thật sự có việc.
    hot = list(rng.permutation(np.unique(ref.ids[:, :30])))
    stop, ready = threading.Event(), threading.Event()
    gpu_lock = threading.Lock()
    results, applied, errors = [], [], []

    def victims(count, visible):
        out = []
        while len(out) < count:
            if hot and rng.random() < 0.5:
                s = int(hot.pop())
            else:
                s = int(rng.integers(0, visible))
            if live.dead_at[s] == ALIVE and s not in out:
                out.append(s)
        return out

    def agent(a):
        bind()
        i = 0
        while not stop.is_set():
            j = (a * 7 + i) % len(queries)
            i += 1
            begin = clock()
            with gpu_lock:
                n, v = live.snapshot()
                ids, dropped, kept = find_live(index, base, queries[j], n, v, live.dead_at)
            results.append((j, n, v, ids, dropped, kept, begin, clock()))

    def writer(path):
        bind()
        with closing(sqlite3.connect(path)) as db:
            cv.require(db.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal", "Thiếu WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("CREATE TABLE vectors(slot INTEGER PRIMARY KEY, v BLOB NOT NULL)")
            db.execute("CREATE TABLE ops(seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, "
                       "old_slot INTEGER NOT NULL, new_slot INTEGER)")
            ready.wait()
            next_slot = first
            for b in range(1, batches + 1):
                begin = clock()
                lo = next_slot
                chunk = base[lo:lo + per_batch]
                # 32 thêm mới + 16 sửa (vector mới ở cuối) ; bản cũ của 16 hàng sửa và 16 hàng xoá bị bỏ
                dead = victims(UPDATES + DELETES, live.snapshot()[0])
                with db:
                    db.executemany("INSERT INTO vectors VALUES (?, ?)",
                                   ((lo + i, memoryview(row)) for i, row in enumerate(chunk)))
                    db.executemany("INSERT INTO ops(kind, old_slot, new_slot) VALUES (?, ?, ?)",
                                   [("update", dead[i], lo + INSERTS + i) for i in range(UPDATES)] +
                                   [("delete", dead[UPDATES + i], None) for i in range(DELETES)])
                commit = clock()
                index.append(lo, chunk)
                live.dead_at[dead] = b                 # trước khi công bố phiên bản b
                with live.lock:
                    live.visible, live.version = lo + len(chunk), b
                applied.append((begin, commit, clock()))
                next_slot += per_batch

    def guard(fn):
        def inner(*a):
            try:
                fn(*a)
            except BaseException as e:  # noqa: BLE001
                errors.append(e)
                stop.set()
                ready.set()
        return inner

    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        path = Path(tmp) / "delta.db"
        threads = [threading.Thread(target=guard(agent), args=(a,)) for a in range(agents)]
        wt = threading.Thread(target=guard(writer), args=(str(path),)) if ops else None
        if wt:
            wt.start()
        t0 = clock()
        for t in threads:
            t.start()
        ready.set()
        if wt:
            wt.join()
        else:
            stop.wait(duration)
        elapsed = clock() - t0
        stop.set()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]

        removed = short = 0
        crossing = 0
        times = np.array(applied) if ops else None
        for j, n, v, ids, dropped, kept, begin, end in results:
            cv.require(max(ids) < n and np.all(live.dead_at[ids] > v), "Trả về hàng đã bị bỏ")
            d, _ = ref.check(j, n, v, live.dead_at, ids)
            cv.require(d == dropped, "Số ứng viên bị bỏ không khớp")
            removed += dropped
            short += kept < speed.K
            if ops:
                crossing += int(np.any((begin < times[:, 2]) & (times[:, 2] < end)))
        if ops:
            with closing(sqlite3.connect(path)) as db:
                count = 0
                for slot, blob in db.execute("SELECT slot, v FROM vectors ORDER BY slot"):
                    cv.require(slot == first + count and blob == base[slot].tobytes(), "Lỗi bản ghi SQLite")
                    count += 1
                cv.require(count == batches * per_batch, "Thiếu bản ghi SQLite")
                marks = np.full(n_total, ALIVE, np.int32)
                for seq, (kind, old, new) in enumerate(
                        db.execute("SELECT kind, old_slot, new_slot FROM ops ORDER BY seq")):
                    marks[old] = seq // (UPDATES + DELETES) + 1
                    cv.require((new is None) == (kind == "delete"), "Sai loại thao tác")
                np.testing.assert_array_equal(marks, live.dead_at)
            codes = index.s.d_col.download(index.pitch * index.s.words).reshape(-1, index.pitch)
            np.testing.assert_array_equal(codes[:, first:first + count], index.s.encode(base[first:first + count]).T)

    lat = [r[-1] - r[-2] for r in results]
    out = dict(agents=agents, ops=ops, queries=len(results), qps=round(len(results) / elapsed, 1),
               latency_ms=pct(lat), dropped_candidates=int(removed), short_results=int(short),
               versions=len({r[2] for r in results}))
    if ops:
        out.update(batches=batches, appended=batches * per_batch,
                   tombstones=int(np.sum(live.dead_at != ALIVE)), crossing=crossing,
                   ops_s=round(batches * (per_batch + DELETES) / (times[-1, 2] - times[0, 0])),
                   write_to_visible_ms=pct(times[:, 2] - times[:, 0]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=synvec_paths.DATA)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    base = np.load(args.data / "base.npy", mmap_mode="r")
    queries = np.load(args.data / "queries.npy")[:32]
    rows, agents_list, repeats, duration, hazard = 49152, [1, 4, 8], 2, 5.0, 5.0
    if args.quick:
        base, queries = base[:65536], queries[:8]
        rows, agents_list, repeats, duration, hazard = 3072, [1, 4], 1, 1.0, 1.0
    n, dim = base.shape
    first = n - rows
    cv.require(first >= speed.GROUP * POOL and rows % (INSERTS + UPDATES) == 0 and first + 3000 + 64 <= n
               and dim * 127**2 < 2**24 and dim % 4 == 0 and base.dtype == np.float32, "Dữ liệu ngoài miền thử")
    sample = base[:first:max(1, first // 100_000)]
    scale = float(np.quantile(np.abs(sample), 0.999))
    gpu = Gpu(args.gpu)
    store = speed.Store(gpu, "int8", base, None, scale)
    index = cv.LiveSearch(gpu, store, 512)
    result = dict(gpu=gpu.name, os=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, sqlite=cv.sqlite3.sqlite_version, n=n, dim=dim,
                  queries=len(queries), pool=POOL, per_batch=dict(inserts=INSERTS, updates=UPDATES,
                  deletes=DELETES), rows=rows, read_only_seconds=duration,
                  percentiles=[50, 95, 99, 100], inplace=[], cow=[])
    try:
        for r in range(repeats):
            row = inplace(index, base, first, hazard)
            result["inplace"].append(row)
            print("inplace", row, file=sys.stderr, flush=True)
        print("NumPy...", file=sys.stderr, flush=True)
        for r in range(repeats):
            for agents in (agents_list if r % 2 == 0 else agents_list[::-1]):
                for ops in ((False, True) if r % 2 == 0 else (True, False)):
                    row = cow(index, base, queries, first, scale, agents, rows, ops, duration, seed=r)
                    row["round"] = r + 1
                    result["cow"].append(row)
                    print(row, file=sys.stderr, flush=True)
    finally:
        index.close()
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
