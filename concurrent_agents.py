"""Nhiều agent cùng hỏi trong lúc SQLite ghi liên tục và chỉ mục 8 bit trên card được nối thêm.

Hai cách phục vụ cùng một chỉ mục:
  serial  - mỗi agent tự quét một câu hỏi, các agent xếp hàng qua một khoá (một lượt quét/câu).
  batched - một luồng gom mọi câu hỏi đang chờ (tối đa Q) rồi quét một lượt chung (luôn rộng Q, đệm thêm).
  flex    - như batched nhưng chọn nhân quét hẹp nhất (1, 2, 4 hoặc 8 câu) đủ chứa số câu đang chờ.
Mỗi kết quả được đối chiếu với NumPy độc lập ở đúng số hàng đã công bố lúc quét.

Chạy: python concurrent_agents.py [--quick] [--flex]
JSON ra stdout, tiến độ ra stderr. Tái dùng LiveSearch/Reference của concurrent_vectors.py.
"""
import argparse
import json
import platform
import queue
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
from experiments.quant_1m import speed  # noqa: E402
from synbit import rust_core  # noqa: E402
from synbit.backends import Runner  # noqa: E402
from synbit.cuda import Gpu  # noqa: E402

BATCH = 64          # cỡ lô ghi SQLite
MAX_Q = 8           # số câu hỏi tối đa trong một lượt quét chung


class Reader(speed.Search):
    """Quét MAX_Q câu hỏi một lượt trên cột của LiveSearch (bước cột cố định, đầu ra dày đặc)."""

    def __init__(self, index, nq):
        super().__init__(index.gpu, index.s, "synbit", nq)
        self.pitch = index.pitch
        src = speed.synbit_source("int8", nq)
        new = src.replace("words: i32, n: i32)", "words: i32, n: i32, stride: i32)")
        for j in range(nq):
            new = new.replace(f"o[{j} * n + t]", f"o[{j} * stride + t]")
        cv.require(new != src and "stride + t" in new, "Không dựng được nhân quét nhiều câu")
        self.score_runner.close()
        self.score_runner = Runner(index.gpu, rust_core.compile_source(new))

    def close(self):
        for obj in (self.score_runner, self.gmax, self.gather):
            obj.close()
        super().close()

    def score(self, q):
        code = self.prepare(q)
        if self.d_q is None:
            self.d_q = self.gpu.alloc(code.nbytes)
        self.d_q.upload(code)
        n = self.s.n
        self.run(self.score_runner, n, self.d_dummy, [self.s.words, self.pitch, n],
                 [(self.s.d_col, self.pitch * self.s.words), (self.d_q, code.size),
                  (self.d_scores, self.nq * n)])

    def find(self, base, q, visible):
        """q: [nq, dim]. Trả về danh sách nq mảng 10 mã."""
        self.s.n = visible
        self.blocks = -(-visible // speed.GROUP)
        return self.search(q, cv.CANDIDATES, "float32", base[:visible], None)


def pct(values):
    return [round(float(x * 1000), 3) for x in np.percentile(values, [50, 95, 99, 100])]


def run_config(index, readers, ref, mode, agents, write, duration):
    reader = readers[max(readers)]
    base, queries = ref.base, ref.queries
    n_total = len(base)
    first = ref.first
    ctx = index.ctx
    gpu = index.gpu

    def bind():
        gpu._ck(gpu.cu.cuCtxSetCurrent(ctx))

    # Đưa card về trạng thái xuất phát: phần đuôi xoá (ghi) hoặc đã đầy đủ (chỉ đọc).
    bind()
    if write:
        blank = np.zeros_like(base[:512])
        for lo in range(first, n_total, len(blank)):
            index.append(lo, blank[:min(len(blank), n_total - lo)])
        visible = first
    else:
        for lo in range(first, n_total, 512):
            index.append(lo, base[lo:lo + 512])
        visible = n_total
    for q in queries[:8]:
        index.find(base, q, visible)
    for rd in readers.values():
        rd.find(base, queries[:rd.nq], visible)

    lock = threading.Lock()          # bảo vệ `visible` và danh sách bản ghi ghi
    gpu_lock = threading.Lock()      # chế độ serial: một lượt quét một lúc
    stop = threading.Event()
    writes, results = [], []
    inbox = queue.Queue()
    sizes, widths = [], []
    state = {"visible": visible}

    def snapshot():
        with lock:
            return state["visible"]

    def agent(a):
        bind()
        i = 0
        while not stop.is_set():
            j = (a * 7 + i) % len(queries)
            i += 1
            submit = clock()
            if mode == "serial":
                with gpu_lock:
                    n = snapshot()
                    ids = index.find(base, queries[j], n)
                done = clock()
            else:
                slot = [j, None, None, threading.Event()]
                inbox.put(slot)
                slot[3].wait()
                n, ids = slot[1], slot[2]
                done = clock()
            results.append((j, n, ids, submit, done))

    def batcher():
        bind()
        while True:
            try:
                got = [inbox.get(timeout=0.05)]
            except queue.Empty:
                if bstop.is_set():
                    return
                continue
            while len(got) < reader.nq:
                try:
                    got.append(inbox.get_nowait())
                except queue.Empty:
                    break
            n = snapshot()
            rd = reader if mode == "batched" else readers[min(w for w in readers if w >= len(got))]
            rows = [queries[s[0]] for s in got]
            rows += [rows[0]] * (rd.nq - len(rows))    # đệm bằng câu đầu, bỏ kết quả
            found = rd.find(base, np.ascontiguousarray(rows), n)
            sizes.append(len(got))
            widths.append(rd.nq)
            for s, ids in zip(got, found):
                s[1], s[2] = n, ids
                s[3].set()

    def writer(path):
        bind()
        with closing(sqlite3.connect(path)) as db:
            cv.require(db.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal", "Thiếu WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("CREATE TABLE vectors(id INTEGER PRIMARY KEY, v BLOB NOT NULL)")
            ready.wait()
            for lo in range(first, n_total, BATCH):
                begin = clock()
                chunk = base[lo:lo + BATCH]
                with db:
                    db.executemany("INSERT INTO vectors VALUES (?, ?)",
                                   ((lo + i, memoryview(row)) for i, row in enumerate(chunk)))
                commit = clock()
                index.append(lo, chunk)
                with lock:
                    state["visible"] = lo + len(chunk)
                    writes.append((begin, commit, clock()))

    bstop = threading.Event()
    ready = threading.Event()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        path = Path(tmp) / "delta.db"
        errors = []
        bt = wt = None

        def guard(fn):
            def inner(*a):
                try:
                    fn(*a)
                except BaseException as e:  # noqa: BLE001
                    errors.append(e)
                    stop.set()
                    ready.set()
            return inner

        threads = [threading.Thread(target=guard(agent), args=(a,)) for a in range(agents)]
        if mode != "serial":
            bt = threading.Thread(target=guard(batcher))
            bt.start()
        if write:
            wt = threading.Thread(target=guard(writer), args=(str(path),))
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
        bstop.set()
        if bt:
            bt.join()
        if errors:
            raise errors[0]

        # Kiểm: kết quả từng câu so với NumPy độc lập, sau đó kiểm kho SQLite và cột trên card.
        crossing = probes_seen = 0
        recall_list = []
        times = np.array(writes) if write else None
        for j, n, ids, begin, end in results:
            cv.require(n == n_total or (n - first) % BATCH == 0 and max(ids) < n, "Đọc lô dở dang")
            ref.check(j, n, ids)
            if write:
                crossing += int(np.any((begin < times[:, 2]) & (times[:, 2] < end)))
            if j in ref.probes:
                probe = ref.probes[j]
                if first <= probe < n:
                    cv.require(probe in ids, "Thiếu hàng mới khi tìm chính nó")
                    probes_seen += 1
            elif ref.truth is not None:
                gold = ref.truth[j]
                top = gold[gold < n][:speed.K]
                cv.require(len(top) == speed.K, "Thiếu đáp án")
                recall_list.append(len(np.intersect1d(ids, top)) / speed.K)
        if write:
            with closing(sqlite3.connect(path)) as db:
                count = 0
                for i, blob in db.execute("SELECT id,v FROM vectors ORDER BY id"):
                    cv.require(i == first + count and blob == base[i].tobytes(), "Lỗi bản ghi SQLite")
                    count += 1
                cv.require(count == n_total - first, "Thiếu bản ghi SQLite")
        codes = index.s.d_col.download(index.pitch * index.s.words).reshape(-1, index.pitch)
        np.testing.assert_array_equal(codes[:, first:], index.s.encode(base[first:]).T)

    lat = [e - b for _, _, _, b, e in results]
    out = dict(mode=mode, agents=agents, write=write, queries=len(results),
               qps=round(len(results) / elapsed, 1), latency_ms=pct(lat),
               crossing=crossing, probes_seen=probes_seen,
               recall10=round(float(np.mean(recall_list)), 4) if recall_list else None,
               versions=len({r[1] for r in results}))
    if mode != "serial":
        out["mean_batch"] = round(float(np.mean(sizes)), 2)
        out["mean_width"] = round(float(np.mean(widths)), 2)
    if write:
        out.update(rows_s=round((n_total - first) / (times[-1, 2] - times[0, 0])),
                   write_to_visible_ms=pct(times[:, 2] - times[:, 0]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=synvec_paths.DATA)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--flex", action="store_true", help="so serial, batched (rộng 8) và flex ở 1-8 agent")
    args = parser.parse_args()
    base = np.load(args.data / "base.npy", mmap_mode="r")
    queries = np.load(args.data / "queries.npy")[:32]
    agent_counts, rows, repeats, duration = [1, 4, 8, 16], 65536, 2, 5.0
    if args.quick:
        base, queries = base[:65536], queries[:8]
        agent_counts, rows, repeats, duration = [1, 4, 8], 8192, 1, 1.0
    modes = ("serial", "batched")
    if args.flex:
        modes = ("serial", "batched", "flex")
        agent_counts = [1, 2, 3, 4, 6, 8] if not args.quick else [1, 2, 4]
    n, dim = base.shape
    first = n - rows
    cv.require(first >= speed.GROUP * cv.CANDIDATES and dim * 127**2 < 2**24 and dim % 4 == 0
               and n * (dim // 4) < 2**31 and base.dtype == np.float32, "Dữ liệu ngoài miền thử")
    sample = base[:first:max(1, first // 100_000)]
    scale = float(np.quantile(np.abs(sample), 0.999))
    gpu = Gpu(args.gpu)
    probes = sorted({first, first + rows // 2})
    truth = None if args.quick else np.load(args.data / "published_neighbors.npy")[:len(queries)]
    print("NumPy...", file=sys.stderr, flush=True)
    ref = cv.Reference(base, queries, first, scale, probes, truth)
    store = speed.Store(gpu, "int8", base, None, scale)
    index = cv.LiveSearch(gpu, store, 512)   # 512: lô điền trước, lô ghi thật dùng 64
    readers = {w: Reader(index, w) for w in ((1, 2, 4, 8) if args.flex else (MAX_Q,))}
    result = dict(gpu=gpu.name, os=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, sqlite=cv.sqlite3.sqlite_version, n=n, dim=dim,
                  queries=len(queries), batch=BATCH, max_q=MAX_Q, rows=rows,
                  read_only_seconds=duration, percentiles=[50, 95, 99, 100], runs=[])
    try:
        for r in range(repeats):
            order = [(m, a, w) for a in agent_counts for m in modes for w in (False, True)]
            if r % 2:
                order.reverse()
            for mode, agents, write in order:
                row = run_config(index, readers, ref, mode, agents, write, duration)
                row["round"] = r + 1
                result["runs"].append(row)
                print(row, file=sys.stderr, flush=True)
    finally:
        for rd in readers.values():
            rd.close()
        index.close()
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
