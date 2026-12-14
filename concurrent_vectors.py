"""Ghi SQLite và thêm vào chỉ mục 8 bit trong lúc SynBit tìm trên một phiên bản cố định.

Chạy: python concurrent_vectors.py.
Kết quả JSON ra stdout, tiến độ ra stderr. Chỉ tạo kho SQLite tạm trên ổ của thí nghiệm.
"""
import argparse
import ctypes as C
import json
import platform
import sqlite3
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from time import perf_counter as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synvec_paths  # noqa: E402,F401  (thêm SynBit vào đường dẫn)
from experiments.quant_1m import recall, speed
from synbit import rust_core
from synbit.backends import Runner
from synbit.cuda import Gpu

CANDIDATES = 50
APPEND = """def append(t: index, src: u32s, dst: u32s, pitch: i32, first: i32, count: i32) -> None:
    col = t // count
    row = t % count
    dst[col * pitch + first + row] = src[t]
"""


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


class LiveSearch(speed.Search):
    """Một truy vấn mỗi lượt. Bước cột cố định, chỉ quét các hàng đã công bố."""

    def __init__(self, gpu, store, max_batch):
        super().__init__(gpu, store, "synbit", 1)
        self.pitch = store.n
        self.stream = gpu.stream()
        self.writer = Runner(gpu, rust_core.compile_source(APPEND))
        self.writer.stream = self.stream
        size = 4 * store.words * max_batch
        self.staging = gpu.alloc(size)
        self.scratch = gpu.alloc(size)
        self.ctx = C.c_void_p()
        gpu._ck(gpu.cu.cuCtxGetCurrent(C.byref(self.ctx)))
        gpu.sync()

    def close(self):
        self.gpu.sync()
        self.gpu.free_stream(self.stream)
        for obj in (self.writer, self.score_runner, self.gmax, self.gather):
            obj.close()
        self.staging.free()
        self.scratch.free()
        self.s.d_col.free()
        super().close()

    def append(self, first, rows):
        # Chỉ luồng ghi dùng vùng tạm và hàng đợi này.
        packed = np.ascontiguousarray(self.s.encode(rows).T)
        require(first + len(rows) <= self.pitch and packed.nbytes <= self.staging.nbytes,
                "Lô vượt vùng đã cấp")
        self.staging.upload_in_order(packed, self.stream)
        self.run(self.writer, packed.size, self.scratch, [self.pitch, first, len(rows)],
                 [(self.staging, packed.size), (self.s.d_col, self.pitch * self.s.words)])

    def score(self, q):
        # Với đúng một truy vấn, bước cột chỉ dùng để đọc vector, đầu ra bắt đầu ở 0.
        code = self.prepare(q)
        if self.d_q is None:
            self.d_q = self.gpu.alloc(code.nbytes)
        self.d_q.upload(code)
        self.run(self.score_runner, self.s.n, self.d_dummy, [self.s.words, self.pitch],
                 [(self.s.d_col, self.pitch * self.s.words), (self.d_q, code.size),
                  (self.d_scores, self.s.n)])

    def find(self, base, q, visible):
        self.s.n = visible
        self.blocks = -(-visible // speed.GROUP)
        return self.search(q[None], CANDIDATES, "float32", base[:visible], None)[0]


class Reference:
    """NumPy độc lập. Giữ 50 ứng viên phần cố định và mọi điểm ở phần có thể thay đổi."""

    def __init__(self, base, queries, first, scale, probes, truth):
        self.base, self.first, self.truth = base, first, truth
        self.queries = np.vstack((queries, base[probes]))
        self.probes = dict(enumerate(probes, len(queries)))
        q = recall.int8_global(self.queries, scale)

        def scores(lo, hi):
            return q @ recall.int8_global(base[lo:hi], scale).T

        self.ids, self.values = recall.top(scores, first, len(q), CANDIDATES)
        self.tail = scores(first, len(base))

    def check(self, j, n, found):
        vals = np.r_[self.values[j], self.tail[j, :n - self.first]]
        threshold = np.partition(vals, -CANDIDATES)[-CANDIDATES]
        pick = np.flatnonzero(vals >= threshold)
        ids = np.r_[self.ids[j], np.arange(self.first, n)][pick]
        cand = ids[np.lexsort((ids, -vals[pick]))[:CANDIDATES]]
        expected = recall.rerank(cand[None], self.queries[j:j+1], self.base.__getitem__, CANDIDATES)[0]
        np.testing.assert_array_equal(found, expected, err_msg=f"Câu {j}, phiên bản {n}")


def ms(values):
    return [round(float(x * 1000), 3) for x in np.percentile(values, [50, 95, 99, 100])]


def trial(index, ref, batch, rows, mixed):
    base, queries = ref.base, ref.queries
    first = len(base) - rows
    # Xoá dấu vết đợt trước trên card. Không có bản mới nào dùng được trước khi ghi.
    blank = np.zeros_like(base[:512])
    for lo in range(first, len(base), len(blank)):
        blank = blank[:len(base)-lo]
        index.append(lo, blank)
    for q in queries[:8]:
        index.find(base, q, first)

    lock = threading.Lock()
    start = threading.Barrier(2, timeout=60)
    visible = first
    writes, reads = [], []

    def write(path):
        nonlocal visible
        index.gpu._ck(index.gpu.cu.cuCtxSetCurrent(index.ctx))
        with closing(sqlite3.connect(path)) as db:
            require(db.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal", "Thiếu WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("CREATE TABLE vectors(id INTEGER PRIMARY KEY, v BLOB NOT NULL)")
            if mixed:
                start.wait()
            for lo in range(first, len(base), batch):
                begin = clock()
                chunk = base[lo:lo + batch]
                with db:
                    db.executemany("INSERT INTO vectors VALUES (?, ?)",
                                   ((lo+i, memoryview(row)) for i, row in enumerate(chunk)))
                commit = clock()
                index.append(lo, chunk)
                with lock:
                    visible = lo + len(chunk)
                    writes.append((begin, commit, clock()))

    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        path = Path(tmp) / "delta.db"
        if mixed:
            with ThreadPoolExecutor(max_workers=1) as pool:
                writer = pool.submit(write, path)
                start.wait()
                while not writer.done():
                    j = len(reads) % len(queries)
                    begin = clock()
                    with lock:
                        n = visible
                    if n == len(base):
                        break
                    ids = index.find(base, queries[j], n)
                    end = clock()
                    reads.append((j, n, ids, begin, end))
                writer.result()
        else:
            write(path)

        require(visible == len(base), "Chưa công bố hết dữ liệu")
        times = np.array(writes)
        elapsed = times[-1, 2] - times[0, 0]
        result = dict(batch=batch, rows=rows, rows_s=round(rows / elapsed),
                      sqlite_ms=ms(times[:, 1] - times[:, 0]),
                      commit_to_visible_ms=ms(times[:, 2] - times[:, 1]),
                      write_to_visible_ms=ms(times[:, 2] - times[:, 0]))
        if mixed:
            # Phát lại đúng cặp (truy vấn, số hàng), không có luồng ghi.
            replay = []
            for j, n, ids, _, _ in reads:
                t = clock()
                again = index.find(base, queries[j], n)
                replay.append(clock() - t)
                np.testing.assert_array_equal(again, ids)
            crossing = new_hits = probes_seen = 0
            recalls = []
            for j, n, ids, begin, end in reads:
                require((n-first) % batch == 0 and max(ids) < n, "Đọc lô dở dang")
                ref.check(j, n, ids)
                crossing += int(np.any((begin < times[:, 2]) & (times[:, 2] < end)))
                new_hits += int(max(ids) >= first)
                if j in ref.probes:
                    probe = ref.probes[j]
                    if first <= probe < n:
                        require(probe in ids, "Thiếu hàng mới khi tìm chính nó")
                        probes_seen += 1
                elif ref.truth is not None:
                    gold = ref.truth[j]
                    top = gold[gold < n][:speed.K]
                    require(len(top) == speed.K, "Thiếu đáp án cho phiên bản này")
                    recalls.append(len(np.intersect1d(ids, top)) / speed.K)
            require(crossing > 0, "Không có lần công bố nào trong lúc tìm")
            result.update(searches=len(reads), crossing=crossing,
                          new_hits=new_hits, probes_seen=probes_seen,
                          scored=len(recalls), recall10=float(np.mean(recalls)) if recalls else None,
                          search_ms=ms([e-b for _, _, _, b, e in reads]), replay_ms=ms(replay),
                          versions=len({r[1] for r in reads}))
        # Kiểm độc lập sau khi đóng và mở lại kho. Không tính vào thời gian đo.
        with closing(sqlite3.connect(path)) as db:
            count = 0
            for i, blob in db.execute("SELECT id,v FROM vectors ORDER BY id"):
                require(i == first + count and blob == base[i].tobytes(), "Lỗi bản ghi SQLite")
                count += 1
            require(count == rows, "Thiếu bản ghi SQLite")
        codes = index.s.d_col.download(index.pitch * index.s.words).reshape(-1, index.pitch)
        np.testing.assert_array_equal(codes[:, first:], index.s.encode(base[first:]).T)
        for i in (first, first + rows//2, len(base)-1):
            require(i in index.find(base, base[i], visible), f"Không tìm được hàng mới {i}")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=synvec_paths.DATA)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    base = np.load(args.data / "base.npy", mmap_mode="r")
    queries = np.load(args.data / "queries.npy")[:32]
    plans = [(1, 2048), (64, 65536), (512, 65536)]
    repeats = 3
    if args.quick:
        base, queries = base[:65536], queries[:8]
        plans, repeats = [(1, 128), (64, 4096), (512, 16384)], 1
    n, dim = base.shape
    first = n - max(rows for _, rows in plans)
    require(first >= speed.GROUP * CANDIDATES and dim * 127**2 < 2**24 and dim % 4 == 0
            and n * (dim//4) < 2**31 and base.dtype == np.float32, "Dữ liệu ngoài miền thử")
    sample = base[:first:max(1, first//100_000)]
    scale = float(np.quantile(np.abs(sample), 0.999))
    gpu = Gpu(args.gpu)
    print("NumPy...", file=sys.stderr, flush=True)
    probes = sorted({n - rows + offset for _, rows in plans for offset in (0, rows//2)})
    truth = None if args.quick else np.load(args.data / "published_neighbors.npy")[:len(queries)]
    ref = Reference(base, queries, first, scale, probes, truth)
    store = speed.Store(gpu, "int8", base, None, scale)
    index = LiveSearch(gpu, store, max(b for b, _ in plans))
    result = dict(gpu=gpu.name, os=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, sqlite=sqlite3.sqlite_version, n=n, dim=dim,
                  queries=len(queries), probes=probes, scale=scale, percentiles=[50, 95, 99, 100],
                  write_only=[], mixed=[])
    try:
        for r in range(repeats):
            for batch, rows in plans[r:] + plans[:r]:
                for mixed in ([False, True] if r % 2 == 0 else [True, False]):
                    mode = "mixed" if mixed else "write_only"
                    row = trial(index, ref, batch, rows, mixed)
                    result[mode].append(row)
                    print(r+1, mode, row, file=sys.stderr, flush=True)
    finally:
        index.close()
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
