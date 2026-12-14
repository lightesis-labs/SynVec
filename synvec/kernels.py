"""Chấm điểm 8 bit và chọn ứng viên: một cách trên card (nhân SynBit), một cách trên CPU (NumPy).

Hai cách cho ra CÙNG điểm nguyên: tích int8 x int8 cộng dồn tối đa dim * 127^2 < 2^24 nên float32 trên CPU
cũng chính xác tuyệt đối, bất kể thứ tự cộng. Chọn ứng viên: mọi hàng có điểm >= điểm thứ c (kể cả hoà),
nên kết quả không phụ thuộc cách chia đoạn; thứ tự cuối cùng do (điểm giảm, id tăng) quyết định.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import paths  # noqa: F401  (thêm SynBit vào đường dẫn)
from experiments.quant_1m import speed
from synbit import rust_core
from synbit.backends import Runner

GROUP = speed.GROUP
LOWEST = -2147483647          # điểm của hàng bị loại (chết hoặc không thoả bộ lọc)
I32_MIN, I32_MAX = -2147483648, 2147483647
# nhân chấm điểm nhận đúng 1, 2, 4 hoặc 8 câu một lượt: lượt m câu dùng cỡ nhỏ nhất đủ chứa (nhân 8 câu chạy cho
# một câu chậm hơn khoảng hai lần so với nhân 1 câu)
WIDTHS = (1, 2, 4, 8)


def width_for(m):
    return next(w for w in WIDTHS if w >= m)


class Scan:
    """Điểm của một lượt quét m câu trên `used` hàng đầu của một đoạn, đang nằm trên card."""

    def __init__(self, buf, pitch, used, m):
        self.buf, self.pitch, self.used, self.m = buf, pitch, used, m
        self.block_max = None               # [m, khối 64 hàng] trên máy, tính một lần khi cần

# Ba nhân dưới đây làm cho cả lượt m câu trong một lần gọi: điểm câu j nằm ở ô j * pitch.. của sc.
KEEP = f"""def keep(t: index, sc: i32s, cols: i32s, bounds: i32s, ncols: i32, pitch: i32, used: i32) -> None:
    j = t // used
    row = t % used
    bad = 0
    c = 0
    while c < ncols:
        x = cols[c * pitch + row]
        at = (j * ncols + c) * 2
        if x < bounds[at]:
            bad = 1
        if x > bounds[at + 1]:
            bad = 1
        c += 1
    if bad == 1:
        sc[j * pitch + row] = {LOWEST}
"""
GMAX = f"""def gmax(g: index, sc: i32s, blocks: i32, used: i32, pitch: i32) -> i32:
    base = (g // blocks) * pitch
    first = (g % blocks) * {GROUP}
    last = min(first + {GROUP}, used)
    m = sc[base + first]
    i = first + 1
    while i < last:
        x = sc[base + i]
        if x > m:
            m = x
        i += 1
    return m
"""
GATHER = f"""def gather(t: index, sc: i32s, which: i32s, gid: i32s, used: i32, per_query: i32, pitch: i32) -> i32:
    slot = t // {GROUP}
    g = gid[slot]
    if g < 0:
        return {LOWEST}
    i = g * {GROUP} + t % {GROUP}
    if i >= used:
        return {LOWEST}
    return sc[which[slot // per_query] * pitch + i]
"""
COPY = """def copy(t: index, src: u32s, dst: u32s, pitch: i32, first: i32, count: i32) -> None:
    col = t // count
    row = t % count
    dst[col * pitch + first + row] = src[t]
"""
SCATTER = """def scatter(t: index, dst: i32s, at: i32s, val: i32s) -> None:
    dst[at[t]] = val[t]
"""


def quantize(x, scale):
    return np.clip(np.rint(np.asarray(x, np.float32) * np.float32(127.0 / scale)), -127, 127).astype(np.int8)


def pack_rows(x, scale, words):
    """[m, dim] float32 -> [words, m] uint32 (cột trước; byte thấp nhất là chiều đầu)."""
    raw = np.zeros((len(x), words * 4), np.int8)
    raw[:, :x.shape[1]] = quantize(x, scale)
    return np.ascontiguousarray(raw.view(np.uint32).T)


def query_code(q, scale, words):
    raw = np.zeros(words * 4, np.int8)
    raw[:len(q)] = quantize(q, scale)
    return raw.astype(np.int32)


def pick(scores, ids, c):
    """Mọi vị trí có điểm >= điểm thứ c (bỏ LOWEST), xếp theo (điểm giảm, id tăng)."""
    live = np.flatnonzero(scores > LOWEST)
    if len(live) > c:
        thr = np.partition(scores[live], len(live) - c)[len(live) - c]
        live = live[scores[live] >= thr]
    return live[np.lexsort((ids[live], -scores[live].astype(np.int64)))]


def cpu_scores(codes, used, qcodes, chunk=4096):
    """Điểm int8 của nhiều câu trên CPU, giống hệt card. codes: [words, cap] uint32 (cột trước); qcodes: [m, 4 * words].
    Trả về [m, used]. Không chuyển vị: xem mỗi khối là [words, hàng, 4 byte] rồi cộng 4 tích ma trận float32 (chính
    xác vì tổng < 2^24). Các khối chạy song song trên mọi lõi (NumPy nhả khoá GIL khi đổi kiểu và nhân)."""
    words, m = codes.shape[0], len(qcodes)
    qb = qcodes.astype(np.float32).reshape(m, words, 4)
    out = np.empty((m, used), np.int32)

    def block(lo):
        hi = min(used, lo + chunk)
        raw = codes[:, lo:hi].view(np.int8).reshape(words, hi - lo, 4)
        acc = np.zeros((m, hi - lo), np.float32)
        for b in range(4):
            acc += qb[:, :, b] @ raw[:, :, b].astype(np.float32)
        out[:, lo:hi] = acc.astype(np.int32)

    list(_POOL.map(block, range(0, used, chunk)))
    return out


_POOL = ThreadPoolExecutor(os.cpu_count() or 1, thread_name_prefix="synvec-cpu")   # luồng chỉ tạo khi cần


def cpu_keep(scores, cols, used, bounds):
    """Đặt LOWEST cho hàng không thoả. cols: [ncols, cap] int32; bounds: [ncols, 2]."""
    bad = np.zeros(used, bool)
    for c, (lo, hi) in enumerate(bounds):
        if lo > I32_MIN or hi < I32_MAX:
            x = cols[c, :used]
            bad |= (x < lo) | (x > hi)
    scores[bad] = LOWEST
    return scores


class GpuKernels:
    """Các nhân dùng chung cho mọi đoạn trên một card. Gọi dưới khoá card."""

    def __init__(self, gpu, max_batch):
        self.gpu = gpu
        self.score = {w: Runner(gpu, rust_core.compile_source(speed.synbit_source("int8", w)))
                      for w in WIDTHS if w <= width_for(max_batch)}
        self.keep, self.gmax, self.gather, self.copy, self.scatter = (
            Runner(gpu, rust_core.compile_source(src)) for src in (KEEP, GMAX, GATHER, COPY, SCATTER))
        self.bufs = {}

    def _buf(self, name, nbytes):
        """Vùng nhớ card dùng lại theo tên, chỉ cấp lại khi cần lớn hơn."""
        buf = self.bufs.get(name)
        if buf is None or buf.nbytes < nbytes:
            if buf is not None:
                buf.free()
                del self.bufs[name]
            buf = self.bufs[name] = self.gpu.alloc(nbytes)
        return buf

    def _send(self, name, values):
        values = np.ascontiguousarray(values, np.int32).ravel()
        return self._buf(name, values.nbytes).upload(values), len(values)

    def run(self, runner, count, scalars, arrays, out=None):
        runner.reset_status()
        runner.launch(count, out or self._buf("unused", 4 * count), scalars, arrays)
        runner.check()

    def upload_at(self, dst, pitch, first, block):
        """Chép block [rows_kind, m] uint32 vào dst ở cột first..first+m (bước pitch)."""
        block = np.ascontiguousarray(block, np.uint32)
        kinds, m = block.shape
        if not block.size:
            return
        src = self._buf("copy", max(block.nbytes, 1 << 20)).upload(block.ravel())
        self.run(self.copy, block.size, [pitch, first, m], [(src, block.size), (dst, kinds * pitch)])

    def scatter_i32(self, dst, size, at, val):
        if not len(at):
            return
        self.run(self.scatter, len(at), [], [(dst, size), self._send("at", at), self._send("val", val)])

    def scores(self, d_codes, d_cols, pitch, used, qcodes, bounds, d_out=None):
        """Điểm int8 + lọc cho `used` hàng đầu của m câu trong một lượt quét, để lại trên card ở d_out (mặc định:
        vùng chung), câu j bắt đầu ở ô j * pitch. qcodes: int32[m, 4 * words]; bounds: m bộ [ncols, 2]."""
        m, words = len(qcodes), qcodes.shape[1] // 4
        w = width_for(m)
        if d_out is None:
            d_out = self._buf("scores", 4 * w * pitch)
        queries = self._send("q", np.concatenate((qcodes, np.repeat(qcodes[:1], w - m, 0))))  # đệm bằng câu đầu
        self.run(self.score[w], used, [words, pitch],
                 [(d_codes, words * pitch), queries, (d_out, (w - 1) * pitch + used)])
        bounds = np.stack(bounds)
        ncols = bounds.shape[1]
        self.run(self.keep, m * used, [ncols, pitch, used],
                 [(d_out, (m - 1) * pitch + used), (d_cols, ncols * pitch), self._send("bounds", bounds)])
        return Scan(d_out, pitch, used, m)

    def candidates(self, scan, rows, cs):
        """Cho mỗi câu rows[i] của lượt quét: (vị trí, điểm) các hàng thuộc những khối 64 hàng có thể chứa cs[i]
        hàng tốt nhất (bỏ LOWEST). Khối được chọn khi điểm lớn nhất của khối >= điểm lớn nhất thứ c giữa các khối;
        người gọi tự lọc tiếp."""
        used, pitch = scan.used, scan.pitch
        blocks = -(-used // GROUP)
        scores = (scan.buf, (scan.m - 1) * pitch + used)
        if scan.block_max is None:
            out = self._buf("gmax", 4 * scan.m * blocks)
            self.run(self.gmax, scan.m * blocks, [blocks, used, pitch], [scores], out)
            scan.block_max = out.download(scan.m * blocks, np.int32).reshape(scan.m, blocks).copy()
        chosen = []
        for row, c in zip(rows, cs):
            gmax = scan.block_max[row]
            live = np.flatnonzero(gmax > LOWEST)
            if len(live) > c:
                thr = np.partition(gmax[live], len(live) - c)[len(live) - c]
                live = live[gmax[live] >= thr]
            chosen.append(live)
        per_query = max(len(g) for g in chosen)
        if not per_query:
            return [(np.empty(0, np.int64), np.empty(0, np.int32)) for _ in rows]
        table = np.full((len(rows), per_query), -1, np.int32)
        for line, g in zip(table, chosen):
            line[:len(g)] = g
        count = table.size * GROUP
        out = self._buf("cand", 4 * count)
        self.run(self.gather, count, [used, per_query, pitch],
                 [scores, self._send("which", rows), self._send("gid", table)], out)
        vals = out.download(count, np.int32).reshape(len(rows), -1).copy()
        result = []
        for line, g in zip(vals, chosen):
            pos = (g[:, None].astype(np.int64) * GROUP + np.arange(GROUP)).ravel()
            val = line[:len(pos)]
            keep = (pos < used) & (val > LOWEST)
            result.append((pos[keep], val[keep]))
        return result

    def close(self):
        for r in (*self.score.values(), self.keep, self.gmax, self.gather, self.copy, self.scatter):
            r.close()
        for buf in self.bufs.values():
            buf.free()
        self.bufs = {}


def log(*parts):
    print("[synvec]", *parts, file=sys.stderr, flush=True)
