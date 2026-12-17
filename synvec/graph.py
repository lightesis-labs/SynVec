"""Chỉ mục đồ thị trên card (kiểu CAGRA): tìm GẦN ĐÚNG, chỉ chạy khi người gọi xin bằng tuỳ chọn `graph`.

Dựng: (1) với mỗi hàng tìm KNN hàng giống nhất bằng điểm 8 bit; (2) đếm "đường vòng": cạnh u->v bị coi là thừa bấy
nhiêu lần có hàng xóm w đứng trước v mà w cũng trỏ tới v; (3) mỗi nút giữ DEGREE/2 cạnh ít đường vòng nhất, thêm
DEGREE/2 cạnh ngược. Tìm: mỗi câu một nhóm 256 luồng giữ danh sách `size` hàng tốt nhất, mỗi vòng mở hàng xóm của vài
hàng tốt chưa mở. Điểm chọn đường là số nguyên và hạt giống cố định nên cùng đồ thị, cùng câu luôn ra cùng kết quả.

Đồ thị nằm trong bộ nhớ card khi chạy; cạnh và vị trí các nút được ghi xuống đĩa (dump/parse) để lần mở sau không
phải dựng lại. Mã vector không ghi lại trong tệp: lấy từ các đoạn và đối chiếu bằng CRC32."""
import json
import struct
import threading
import zlib

import numpy as np

from . import kernels as K            # nạp trước synbit: kernels thêm SynBit vào đường dẫn
from synbit import rust_core
from synbit.backends import Runner

KNN, DEGREE = 64, 32
MAX_SIZE = 128                  # danh sách dài nhất: cộng 4 cha * 32 hàng xóm là vừa 256 luồng
MIN_SIZE = 32
TAIL = 4096                     # hàng ghi sau khi dựng được chấm thẳng trên máy; quá số này thì tìm chính xác
DETOUR_CHUNK = 4096
MAGIC = b"SVGRAPH1"

DETOUR = """def detour(t: index, knn: i32s, out: i32s, k0: i32, width: i32) -> None:
    u = k0 + t // width
    i = t % width
    v = knn[u * width + i]
    count = 0
    j = 0
    while j < i:
        row = knn[u * width + j] * width
        k = 0
        while k < i:
            if knn[row + k] == v:
                count += 1
                k = i
            k += 1
        j += 1
    out[u * width + i] = count
"""

# một nhóm 256 luồng cho một câu. sh: [0,256) điểm, [256,512) id, [512,768) đã mở; ô 0..size-1 là danh sách tốt nhất,
# size..total-1 là hàng mới xét. [768,1152) vừa là cờ chọn cha vừa là danh sách mới, [1152,1408) hợp lệ,
# [1408,1416) cha, [1536,1792) tổng từng phần của dot4
WALK = """def walk(t: index, codes: u32s, graph: i32s, query: u32s, seeds: i32s, res: i32s, words: i32, degree: i32, size: i32, parents: i32, iters: i32) -> None:
    sh: i32s = shared(2048)
    q = t // 256
    lane = t % 256
    cands = parents * degree
    total = size + cands
    half = 256 // cands
    if lane < size:
        sh[256 + lane] = -1
    barrier()
    it = 0
    while it < iters:
        if lane < 8:
            sh[1408 + lane] = -1
        if lane < size:
            sh[768 + lane] = 0
            if sh[512 + lane] == 0:
                if sh[256 + lane] >= 0:
                    r = 0
                    i = 0
                    while i < lane:
                        if sh[512 + i] == 0:
                            if sh[256 + i] >= 0:
                                r += 1
                        i += 1
                    if r < parents:
                        sh[768 + lane] = 1
        barrier()
        if lane < size:
            if sh[768 + lane] == 1:
                r = 0
                i = 0
                while i < lane:
                    r += sh[768 + i]
                    i += 1
                sh[1408 + r] = sh[256 + lane]
        barrier()
        if it > 0:
            if sh[1408] < 0:
                it = iters
        if it < iters:
            if lane < size:
                if sh[768 + lane] == 1:
                    sh[512 + lane] = 1
            c = lane // half
            nb = -1
            if it == 0:
                nb = seeds[c]
            else:
                p = sh[1408 + c // degree]
                if p >= 0:
                    nb = graph[p * degree + c % degree]
            s = 0
            if nb >= 0:
                w = lane % half
                base = nb * words
                key = q * words
                while w < words:
                    s += dot4(codes[base + w], query[key + w])
                    w += half
            sh[1536 + lane] = s
            barrier()
            if lane < cands:
                s = 0
                i = 0
                while i < half:
                    s += sh[1536 + lane * half + i]
                    i += 1
                p = -1
                if it == 0:
                    p = seeds[lane]
                else:
                    r = sh[1408 + lane // degree]
                    if r >= 0:
                        p = graph[r * degree + lane % degree]
                sh[size + lane] = s
                sh[256 + size + lane] = p
                sh[512 + size + lane] = 0
            barrier()
            if lane < total:
                me = sh[256 + lane]
                ok = 1
                if me < 0:
                    ok = 0
                elif lane >= size:
                    i = 0
                    while i < lane:
                        if sh[256 + i] == me:
                            ok = 0
                            i = lane
                        i += 1
                sh[1152 + lane] = ok
            if lane < size:
                sh[896 + lane] = -1
            barrier()
            if lane < total:
                if sh[1152 + lane] == 1:
                    s = sh[lane]
                    me = sh[256 + lane]
                    r = 0
                    i = 0
                    while i < total:
                        if sh[1152 + i] == 1:
                            x = sh[i]
                            if x > s:
                                r += 1
                            elif x == s:
                                if sh[256 + i] < me:
                                    r += 1
                        i += 1
                    if r < size:
                        sh[768 + r] = s
                        sh[896 + r] = me
                        sh[1024 + r] = sh[512 + lane]
            barrier()
            if lane < size:
                sh[lane] = sh[768 + lane]
                sh[256 + lane] = sh[896 + lane]
                sh[512 + lane] = sh[1024 + lane]
            barrier()
            it += 1
    if lane < size:
        res[q * size + lane] = sh[256 + lane]
"""


def prune(knn, detour):
    """Đồ thị bậc DEGREE: nửa đầu là cạnh xuôi ít đường vòng nhất, rồi cạnh ngược, còn thiếu thì lấy tiếp cạnh xuôi.
    Ô không lấp được (đồ thị rất nhỏ) có thể trùng hoặc -1; nhân tìm bỏ qua được."""
    n, width = knn.shape
    half = DEGREE // 2
    order = np.argsort(detour.astype(np.int64) * width + np.arange(width), axis=1)
    fwd = np.take_along_axis(knn, order, 1)
    src = np.repeat(np.arange(n, dtype=np.int32), half)
    dst = fwd[:, :half].ravel()
    rank = np.tile(np.arange(half, dtype=np.int32), n)
    o = np.lexsort((rank, dst))
    src, dst = src[o], dst[o]
    first = np.r_[True, dst[1:] != dst[:-1]]
    at = np.arange(len(dst)) - np.maximum.accumulate(np.where(first, np.arange(len(dst)), 0))
    keep = at < half
    rev = np.full((n, half), -1, np.int32)
    rev[dst[keep], at[keep]] = src[keep]
    graph = np.empty((n, DEGREE), np.int32)
    for lo in range(0, n, 100_000):
        f, r = fwd[lo:lo + 100_000], rev[lo:lo + 100_000]
        cand = np.concatenate((f[:, :half], r, f[:, half:]), axis=1)
        s = np.argsort(cand, axis=1, kind="stable")                     # đẩy ô trùng và ô trống xuống cuối
        v = np.take_along_axis(cand, s, 1)
        bad = np.zeros(cand.shape, bool)
        np.put_along_axis(bad, s, np.c_[v[:, 0] < 0, (v[:, 1:] == v[:, :-1]) | (v[:, 1:] < 0)], 1)
        take = np.argsort(bad, axis=1, kind="stable")[:, :DEGREE]
        graph[lo:lo + 100_000] = np.take_along_axis(cand, take, 1)
    return graph


class Kernels:
    """Hai nhân của đồ thị, nạp một lần cho mỗi card, dùng chung ô trạng thái với các nhân khác."""

    def __init__(self, gpu, status):
        self.detour, self.walk = (Runner(gpu, rust_core.compile_source(src)) for src in (DETOUR, WALK))
        for r in (self.detour, self.walk):
            r.status.free()
            r.status = status

    def close(self):
        for r in (self.detour, self.walk):
            r.status = None                                             # ô trạng thái là của GpuKernels
            r.close()


class Graph:
    """Đồ thị của một bộ sưu tập: nút i là hàng `pos[i]` của đoạn `segments[seg[i]]` lúc dựng."""

    def __init__(self, segments, used, seg, pos, words):
        self.segments, self.used, self.seg, self.pos, self.words = segments, used, seg, pos, words
        self.n = len(pos)
        self.seeds = np.random.default_rng(1).integers(0, self.n, 4 * DEGREE).astype(np.int32)
        self.d_rows = self.d_graph = None
        self.nbytes = self.n * 4 * (words + DEGREE)
        self.lock = threading.Lock()

    def tail(self, segments):
        """Các hàng còn sống ghi sau khi dựng: (đoạn, vị trí). None nếu đồ thị hết dùng được (đoạn đã bị thay do
        nén / gom cụm / nạp lại, hoặc hàng mới quá nhiều)."""
        if len(segments) < len(self.segments) or any(a is not b for a, b in zip(self.segments, segments)):
            return None
        si, pos, total = [], [], 0
        for i, s in enumerate(segments):
            first = self.used[i] if i < len(self.used) else 0
            if s.used > first:
                live = first + np.flatnonzero(s.cols[0, first:s.used] == 1)
                total += len(live)
                if total > TAIL:
                    return None
                si.append(np.full(len(live), i, np.int32))
                pos.append(live)
        if not si:
            return np.empty(0, np.int32), np.empty(0, np.int64)
        return np.concatenate(si), np.concatenate(pos)

    def search(self, gpu, kern, kernels, qcodes, size):
        """qcodes: int32[m, 4 * words]. Trả int32[m, size]: số hiệu nút (-1: ô trống). Gọi dưới khoá card."""
        m = len(qcodes)
        parents = 2 if size < 64 else 4
        packed = np.ascontiguousarray(qcodes.astype(np.int8)).view(np.int32)
        out = kern._buf("walk", 4 * m * size)
        kern.begin()
        kernels.walk.launch(256 * m, kern._buf("unused", 4 * 256 * m),
                            [self.words, DEGREE, size, parents, max(24, size // 2)],
                            [(self.d_rows, self.n * self.words), (self.d_graph, self.n * DEGREE),
                             kern._send("walk_q", packed), kern._send("walk_seed", self.seeds), (out, m * size)])
        kern.finish()
        return out.download(m * size, np.int32).reshape(m, size).copy()

    def free(self):
        for buf in (self.d_rows, self.d_graph):
            if buf is not None:
                buf.free()
        self.d_rows = self.d_graph = None


def dump(f, graph, edges, check):
    """Ghi đồ thị ra tệp: MAGIC, đầu JSON, đoạn và vị trí của nút, cạnh, CRC32. check: CRC32 của id và mã các nút."""
    header = json.dumps(dict(words=graph.words, degree=DEGREE, n=graph.n, used=graph.used, check=check)).encode()
    crc = 0
    for part in (MAGIC + struct.pack("<I", len(header)) + header, graph.seg.astype("<i4"), graph.pos.astype("<i4"),
                 edges.astype("<i4")):
        f.write(part)
        crc = zlib.crc32(part, crc)
    f.write(struct.pack("<I", crc))


def parse(data):
    """Ngược với dump: (đầu, đoạn, vị trí, cạnh [n, DEGREE]). Tệp hỏng hoặc chỉ số ngoài phạm vi: ValueError."""
    at = len(MAGIC) + 4
    if len(data) < at + 4 or data[:len(MAGIC)] != MAGIC:
        raise ValueError("sai dấu nhận dạng")
    if zlib.crc32(memoryview(data)[:-4]) != struct.unpack("<I", data[-4:])[0]:
        raise ValueError("CRC32 không khớp")
    size = struct.unpack("<I", data[len(MAGIC):at])[0]
    h = json.loads(data[at:at + size])
    at += size
    n = h["n"]
    if h["degree"] != DEGREE or n < 1 or len(data) != at + 4 * n * (2 + DEGREE) + 4:
        raise ValueError("kích thước đồ thị sai")
    words = np.frombuffer(data, "<i4", n * (2 + DEGREE), at)
    seg, pos, edges = words[:n], words[n:2 * n], words[2 * n:].reshape(n, DEGREE)
    used = np.asarray(h["used"], np.int64)
    if (seg.min() < 0 or seg.max() >= len(used) or (np.diff(seg) < 0).any() or pos.min() < 0
            or (pos >= used[seg]).any() or edges.min() < -1 or edges.max() >= n):
        raise ValueError("chỉ số trong đồ thị ngoài phạm vi")
    return h, seg.astype(np.int32), pos.astype(np.int64), edges.astype(np.int32)


def neighbours(db, codes, rows):
    """KNN hàng giống nhất (điểm 8 bit) của mỗi hàng. codes: [words, n] như trong đoạn; rows: cùng mã, xếp theo hàng.
    Giữ khoá card theo từng lô nhỏ để các câu tìm vẫn chen vào được."""
    n, words = codes.shape[1], codes.shape[0]
    knn = np.empty((n, KNN), np.int32)
    batch = K.width_for(db.max_batch)       # nhân chấm điểm chỉ được nạp tới bề rộng này
    bounds = [np.zeros((0, 2), np.int32)] * batch
    wants = np.full(batch, KNN + 1, np.int32)
    with db.gpu_lock:
        db._bind()
        bufs = []
        try:
            for size in (codes.nbytes, 4, 4 * batch * n):
                bufs.append(db.gpu.alloc(size))
            bufs[0].upload(np.ascontiguousarray(codes))
        except BaseException:
            for b in bufs:
                b.free()
            raise
    d_codes, d_cols, d_scores = bufs
    try:
        for lo in range(0, n, batch):
            ids = np.minimum(np.arange(lo, lo + batch), n - 1)
            qc = np.ascontiguousarray(rows[ids]).view(np.int8).astype(np.int32).reshape(batch, 4 * words)
            with db.gpu_lock:
                db._bind()
                kern = db.kern
                kern.begin()
                scan = kern.scores(d_codes, d_cols, n, n, qc, bounds, d_scores, wait=False)
                kern.queue(0, scan, wants)
                kern.finish()
                found = kern.fetch(0, batch, KNN + 65, False)
            if found is None:           # quá nhiều hàng hoà điểm (dữ liệu trùng): chấm lô này trên máy
                score = K.cpu_scores(codes, n, qc)
                found = [(None, None, None)] * batch
                for j, row in enumerate(score):
                    top = np.argpartition(-row.astype(np.int64), KNN)[:KNN + 1]
                    found[j] = (top, row[top], None)
            for u, (pos, val, _) in zip(range(lo, min(lo + batch, n)), found):
                keep = pos != u
                pos, val = pos[keep], val[keep].astype(np.int64)
                if len(pos) > KNN:
                    top = np.argpartition(-val, KNN - 1)[:KNN]
                    pos, val = pos[top], val[top]
                knn[u] = pos[np.lexsort((pos, -val))][:KNN]
    finally:
        with db.gpu_lock:
            db._bind()
            for b in bufs:
                b.free()
    return knn


def place(db, graph, rows, edges):
    """Đặt đồ thị lên card. rows: mã 8 bit của các nút xếp theo hàng [n, words]; edges: [n, DEGREE]."""
    with db.gpu_lock:
        db._bind()
        graph.d_rows = db.gpu.alloc(rows.nbytes)
        graph.d_rows.upload(rows.ravel())
        graph.d_graph = db.gpu.alloc(edges.nbytes)
        graph.d_graph.upload(edges.ravel())


def build(db, kernels, graph, codes):
    """Dựng đồ thị, đặt lên card và trả các cạnh. codes: [words, n] mã 8 bit của các nút."""
    rows = np.ascontiguousarray(codes.T)
    knn = neighbours(db, codes, rows)
    n = graph.n
    detour = np.empty_like(knn)
    with db.gpu_lock:
        db._bind()
        d_knn, d_out = db.gpu.alloc(knn.nbytes), db.gpu.alloc(knn.nbytes)
        d_knn.upload(knn.ravel())
    try:
        for k0 in range(0, n, DETOUR_CHUNK):
            count = min(DETOUR_CHUNK, n - k0) * KNN
            with db.gpu_lock:
                db._bind()
                kern = db.kern
                kern.begin()
                kernels.detour.launch(count, kern._buf("unused", 4 * count), [k0, KNN],
                                      [(d_knn, knn.size), (d_out, knn.size)])
                kern.finish()
        with db.gpu_lock:
            db._bind()
            detour = d_out.download(knn.size, np.int32).reshape(n, KNN).copy()
    finally:
        with db.gpu_lock:
            db._bind()
            d_knn.free()
            d_out.free()
    edges = prune(knn, detour)
    place(db, graph, rows, edges)
    return edges
