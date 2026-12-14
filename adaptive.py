"""Chữa 3 điểm yếu đo được ở so sánh với Redis (xem SO_VOI_REDIS.md), không đổi cách chấm điểm 8 bit:

1. Bộ lọc rất hẹp (ít hàng khớp) từng mất 33-38 ms vì cả triệu hàng "không thoả" cùng điểm thấp nhất làm bước
   chọn ứng viên phải nhặt gần hết các khối. Nay: ước lượng số hàng khớp bằng một mẫu cột nhỏ; nếu rất ít,
   lấy đúng các hàng khớp (so cột trên CPU) và chấm lại bằng float32 - kết quả chính xác tuyệt đối.
2. Bộ lọc loại các hàng xóm gần nhất (xa = 1) chỉ đúng 65% vì 50 ứng viên 8 bit không đủ: điểm 8 bit sai số nhỏ
   nhưng 100 hàng đầu sát nhau nên xếp lại thứ tự. Nay: sau khi chấm lại bằng float32, nếu mười hàng tốt nhất
   nằm sát cuối danh sách ứng viên (xếp theo điểm 8 bit) thì lấy thêm ứng viên (gấp đôi) rồi chấm lại.
3. Card hạ xung nhịp khi im (P8: 210 MHz) làm câu hỏi kế tiếp ~72 ms. KeepWarm gửi một lượt quét nhẹ đều đặn
   để card không hạ. Khoá xung nhịp bằng nvidia-smi cần quyền quản trị nên không dùng ở đây.

Chạy: python adaptive.py [--quick]   (JSON ra results_adaptive.json, tiến độ ra stderr)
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
import compaction as cp  # noqa: E402
import filtered as flt  # noqa: E402
from experiments.quant_1m import speed  # noqa: E402
from synbit.cuda import Gpu  # noqa: E402

OUT = HERE / "results_adaptive.json"
WIDEN = (cp.TARGET, 2 * cp.TARGET, 4 * cp.TARGET, 8 * cp.TARGET, 16 * cp.TARGET)   # số ứng viên mỗi vòng
EDGE = 0.25         # mười hàng tốt nhất có hạng 8 bit sau mốc này (so với số ứng viên sống) thì lấy thêm
SAMPLE_STRIDE = 64  # mẫu cột: mỗi 64 hàng lấy 1
MAX_SAMPLE_HITS = 4  # mẫu có nhiều nhất ngần này hàng khớp -> thử đường "ít hàng" (mẫu 1/64 nên ước <= ~256 hàng)
SMALL_ROWS = 256     # đường "ít hàng" chỉ nhận tối đa ngần này hàng khớp (chấm float32 hết)


class Adaptive(flt.Filtered):
    def __init__(self, engine, cols, edge=EDGE):
        super().__init__(engine, cols)
        self.edge = edge
        self.sample = {name: np.ascontiguousarray(col[::SAMPLE_STRIDE]) for name, col in cols.items()}
        self.last = {}

    def rank(self, rows, q):
        """10 hàng gần nhất trong `rows` (xếp theo điểm 8 bit giảm dần) + hạng 8 bit lớn nhất trong 10 hàng đó."""
        if not len(rows):
            return rows, 0
        order = np.argsort(rows)
        sorted_rows = rows[order]
        score = self.base[sorted_rows] @ q
        top = np.lexsort((sorted_rows, -score))[:speed.K]
        return sorted_rows[top], int(order[top].max())

    def few_rows(self, ranges):
        """Các hàng khớp nếu chắc chắn ít, ngược lại None (không phải trả giá quét cả cột khi mẫu cho thấy nhiều)."""
        hits = np.ones(len(self.sample["loai"]), bool)
        for name, (lo, hi) in ranges.items():
            hits &= (self.sample[name] >= lo) & (self.sample[name] <= hi)
        if hits.sum() > MAX_SAMPLE_HITS:
            return None
        rows = np.flatnonzero(flt.host_mask(self.cols, ranges))
        return rows if len(rows) <= SMALL_ROWS else None

    def search(self, q, ranges):
        """10 hàng gần nhất thoả bộ lọc (mảng id), kèm cách đã dùng: few | gpu1 | gpuN."""
        rows = self.few_rows(ranges)
        if rows is not None:
            self.last = dict(path="few", candidates=len(rows))
            return self.rank(rows, q)[0]
        n, s = self.engine.n_full, self.engine.search
        s.score(q[None])
        self.mask(n, self.dev, ranges)
        for c in WIDEN:
            c = min(c, s.blocks)
            rows = self.engine.vec_row[s.candidates(c)[0]]
            rows = rows[self.passes(rows, ranges)]
            ids, worst = self.rank(rows, q)
            if len(rows) < c or worst < self.edge * len(rows) or c >= s.blocks:
                break
        self.last = dict(path="gpu" if c == WIDEN[0] else "gpu+", candidates=c)
        return ids


class KeepWarm:
    """Luồng nền quét một câu mỗi `period` giây để card không hạ xung nhịp. Dùng `with warm.lock:` quanh mỗi câu hỏi
    thật vì bộ quét chỉ có một vùng điểm."""

    def __init__(self, engine, query, period):
        self.engine, self.query, self.period = engine, query, period
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.ctx = cp.cv_ctx(engine)
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        gpu = self.engine.gpu
        gpu._ck(gpu.cu.cuCtxSetCurrent(self.ctx))
        while not self.stop.wait(self.period):
            with self.lock:
                self.engine.search.score(self.query[None])
                gpu.sync()

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def recall_vs(data, j, ranges, ids):
    want = data.truth(j, ranges)
    return 1.0 if not len(want) else len(set(map(int, ids)) & set(map(int, want))) / len(want)


def measure(fn, queries, pause=0.0):
    ts = []
    for q in queries:
        if pause:
            time.sleep(pause)
        t = clock()
        fn(q)
        ts.append(clock() - t)
    return [round(float(x) * 1000, 3) for x in np.percentile(ts, [50, 95, 99, 100])]


def main():
    from redis_bench import Data
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    print("dữ liệu và đáp án chính xác...", file=sys.stderr, flush=True)
    data = Data(args.quick)
    gpu = Gpu(0)
    engine = cp.Engine(gpu, data.base, data.scale)
    f = Adaptive(engine, data.cols)
    qs = data.queries
    out = dict(gpu=gpu.name, os=platform.platform(), python=platform.python_version(), numpy=np.__version__,
               n=data.n, queries=len(qs), widen=list(WIDEN), edge=EDGE, small_rows=SMALL_ROWS,
               sample_stride=SAMPLE_STRIDE, plans=[])
    try:
        for q in qs[:4]:
            engine.top(q, None)
        vec_all = np.arange(engine.n_full)
        for name, ranges in [("không lọc", {})] + list(flt.PLANS):
            row = dict(filter=name, passing=int(flt.host_mask(data.cols, ranges).sum()))
            reps = 3
            for label, fn in (("truoc", lambda q: f.pre(q, ranges, f.dev, engine.n_full, vec_all)),
                              ("sau", lambda q: f.search(q, ranges))):
                found, paths, times = {}, [], []
                for q in qs[:4]:
                    fn(q)                  # đánh thức card sau lúc CPU tính đáp án
                for _ in range(reps):
                    for j, q in enumerate(qs):
                        t = clock()
                        found[j] = fn(q)
                        times.append(clock() - t)
                        if label == "sau":
                            paths.append(f.last["path"])
                rec = float(np.mean([recall_vs(data, j, ranges, found[j]) for j in found]))
                row[label] = dict(latency_ms=[round(float(x) * 1000, 3) for x in np.percentile(times, [50, 95, 99, 100])],
                                  recall_at_10=round(rec, 4))
                if label == "sau":
                    row[label]["paths"] = {p: paths.count(p) for p in sorted(set(paths))}
            out["plans"].append(row)
            print(row, file=sys.stderr, flush=True)
        out["edge_sweep"] = []
        for edge in (0.5, 0.25, 0.1):
            f.edge = edge
            for name, ranges in (("không lọc", {}), (flt.PLANS[6][0], flt.PLANS[6][1]), (flt.PLANS[1][0], flt.PLANS[1][1])):
                times, found = [], []
                for q in qs[:4]:
                    f.search(q, ranges)    # đánh thức card sau lúc CPU tính đáp án
                for q in qs:
                    t = clock()
                    found.append(f.search(q, ranges))
                    times.append(clock() - t)
                rec = [recall_vs(data, q_i, ranges, ids) for q_i, ids in enumerate(found)]   # sau vòng đo: tính đáp án làm card hạ xung
                out["edge_sweep"].append(dict(edge=edge, filter=name, recall_at_10=round(float(np.mean(rec)), 4),
                                              latency_ms=[round(float(x) * 1000, 3) for x in np.percentile(times, [50, 95, 99, 100])]))
                print(out["edge_sweep"][-1], file=sys.stderr, flush=True)
        f.edge = EDGE
        out["keep_warm"] = []
        for period in (None, 0.002, 0.005, 0.01):
            for pause in (0.2, 1.0):
                sub = qs[:16] if pause < 1.0 else qs[:8]
                if period is None:
                    ms = measure(lambda q: engine.top(q, None), sub, pause)
                else:
                    with KeepWarm(engine, qs[0], period) as warm:
                        def ask(q):
                            with warm.lock:
                                engine.top(q, None)
                        measure(ask, qs[:4], pause)
                        ms = measure(ask, sub, pause)
                out["keep_warm"].append(dict(beat_period_s=period, pause_s=pause, latency_ms=ms))
                print(out["keep_warm"][-1], file=sys.stderr, flush=True)
    finally:
        f.close()
        engine.close()
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
