"""Một bộ sưu tập vector: kho bền SQLite + chỉ mục 8 bit chia đoạn (trên card, chép tạm lên card, hoặc CPU).

Thư mục của bộ sưu tập:
  data.db              SQLite: meta + rows (nguồn sự thật)
  vectors_<G>.bin      vector float32 của các lô lớn, data.db trỏ vào đây (cũng là nguồn sự thật, xem store.py)
  snapshot.bin         ảnh chụp chỉ mục ở một seq (CRC32; hỏng thì dựng lại từ SQLite)
  graph.bin            chỉ mục đồ thị, nếu đã dựng (CRC32; không khớp dữ liệu thì bỏ, phải dựng lại)
  vec_g<G>_s<I>.f32    vector float32 của đoạn I, thế hệ G (để chấm lại; hệ điều hành tự giữ phần nóng trong RAM)

Đoạn: đoạn cuối lớn dần (gấp đôi, từ segment_rows/64) tới segment_rows (mặc định 2^20, nên 1 triệu hàng là
một đoạn). Đoạn đã đầy hoặc bị đóng lúc dọn thì ghi mới sang đoạn sau.

Chia nhóm (partition_by, tuỳ chọn khi tạo): các hàng cùng giá trị của một cột nằm chung đoạn (tối đa MAX_PARTS
giá trị riêng, phần dư vào các đoạn chung). Mỗi đoạn nhớ biên min–max của từng cột; câu hỏi có bộ lọc bỏ qua cả
đoạn nằm ngoài biên (không quét, không chép lên card). Cách đặt đoạn chỉ ảnh hưởng tốc độ: kết quả luôn giống hệt.
Đoạn hay được quét mà đang nằm ngoài card thì đổi chỗ với đoạn nguội trong card (rebalance).

Tìm kiếm (giống nhau ở mọi cách đặt đoạn):
  1. c = max(TARGET, k). Mỗi đoạn: điểm int8 của mọi hàng còn sống thoả bộ lọc; lấy mọi hàng có điểm >= điểm
     thứ c của đoạn (gộp lại thì chắc chắn chứa c hàng tốt nhất toàn bộ);
  2. gộp các đoạn, xếp (điểm int8 giảm, id tăng), lấy c hàng đầu;
  3. chấm lại bằng float32 (cộng float64 tuần tự theo chiều, giống hệt ở mọi vị trí hàng), giữ k hàng tốt nhất (điểm giảm, id tăng);
     nếu hàng tệ nhất trong k nằm sau mốc EDGE * c theo thứ tự 8 bit thì gấp đôi c (tối đa C_MAX) và làm lại từ
     bước 1; điểm int8 của đoạn đã nằm trên card (hoặc của CPU) được giữ lại, không chấm lại.

Hai cách tìm gần đúng, chỉ khi người hỏi tự chọn (không chọn thì kết quả như trên):
  coarse=N  bước 1 xếp theo số bit khác nhau của chỉ mục 1 bit (nhỏ bằng 1/8 chỉ mục 8 bit, dựng ở lần dùng đầu),
            lấy N hàng rồi chấm lại float32;
  probe=P   chỉ quét P cụm gần câu hỏi nhất (sau build_clusters, xem clusters.py).

Lỗi giữa lúc đổi chỉ mục (đĩa đầy, card lỗi) không để lại chỉ mục thiếu: bộ sưu tập bị đánh dấu `stale`, không
trả lời và không chụp ảnh cho tới khi dựng lại được từ ảnh chụp + SQLite (tự làm trước thao tác kế tiếp).

Nhiều câu hỏi đến cùng lúc được gộp (batching.py): bước 1 quét mỗi đoạn một lần cho tối đa max_batch câu, mỗi
câu vẫn có bộ lọc, k và c riêng nên kết quả giống hệt lúc hỏi từng câu. Khi card đã chấm float32, phần gộp ứng viên
và chốt kết quả chạy ở luồng người hỏi, ngoài self.lock, nên lượt quét sau chạy gối lên; nó chỉ đọc bản sao ứng viên
và mảng cột giữ từ lúc quét.

Ngoài bộ lọc cột (schema.py), mỗi câu hỏi có thể chọn: exclude_ids (bỏ các id đã xem), program + args (chương trình
điểm chạy ngay trên card, programs.py), min_score (bỏ kết quả dưới ngưỡng), group_by (mỗi giá trị cột chỉ lấy hàng tốt
nhất), diversity (bớt các kết quả na ná nhau). Không dùng tới thì đường tìm và kết quả y như khi chưa có chúng.
add_if_new ghi có điều kiện: chỉ ghi khi chưa có id đó và không có hàng nào giống quá ngưỡng (bộ nhớ đệm câu trả
lời, chống ghi trùng ký ức, chống đăng ký trùng khuôn mặt).
"""
import itertools
import json
import math
import ctypes
import mmap
import os
import re
import struct
import threading
import time
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import clusters, native
from . import graph as G
from . import kernels as K
from . import programs as P
from . import schema as S
from .batching import Combiner, Job
from .cache import ResultCache
from .errors import BadRequest
from .keyword import KeywordError, check_mode, check_weight, fuse, split_terms
from synbit.columns import crc32_combine
from synbit.cpu_ref import Fault

MAGIC = b"SYNVECS2"
BUSY_WAIT_S = 2.0
TARGET, C_MAX, EDGE = 50, 800, 0.25
MAX_PARTS = 256                              # số giá trị chia nhóm có đoạn riêng; thêm nữa vào đoạn chung
REBALANCE_EVERY = 8                          # cứ từng này lượt trả lời thì xét đổi chỗ đoạn nóng/nguội trên card
PREFETCH_ROWS, PREFETCH_THREADS = 16, 16     # từng này hàng vector trở lên: đọc song song để ổ SSD có hàng đợi sâu
PREFETCH_PROBES, COLD_READ_NS = 3, 40_000    # đọc thử từng này hàng; một hàng đọc lâu hơn từng này ns thì coi là nằm trên đĩa
_prefetcher = None
MAX_K = 1000                                   # k lớn hơn bị cắt về mức này
COARSE_MAX = 100_000                           # số ứng viên tối đa khi tìm qua chỉ mục 1 bit
HYBRID_DEPTH = 50                              # tìm lai: mỗi bảng xếp hạng lấy ít nhất chừng này hàng trước khi trộn
GROUP_C_MAX = 1024                             # group_by / diversity cần nhiều ứng viên hơn: nới tới mức này
MAX_EXCLUDE = 100_000
MAX_PROGRAMS = 64
PURGE_BATCH = 100_000                          # số hàng hết hạn dọn mỗi lượt
PROGRAM_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


class Unavailable(RuntimeError):
    """Bộ sưu tập tạm thời hoặc hiện không phục vụ được (trả 503 qua mạng)."""


def is_int(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def check_scale(scale):
    """None (tự chốt ở lô ghi đầu) hoặc số dương mà 127/scale còn là float32 hữu hạn khác 0."""
    if scale is None:
        return None
    if isinstance(scale, (int, float, np.integer, np.floating)) and not isinstance(scale, bool) and 0 < scale < math.inf:
        with np.errstate(over="ignore"):
            factor = np.float32(127.0 / scale)
        if 0 < factor < np.inf:
            return float(scale)
    raise BadRequest("scale phải là số dương trong tầm float32 (dữ liệu nằm ngoài tầm này thì đổi đơn vị trước khi ghi)")


def clean_texts(texts, m):
    """texts: None hoặc danh sách m phần tử, mỗi phần tử là chuỗi ghi được (UTF-8) hoặc None."""
    if texts is None:
        return [None] * m
    if not isinstance(texts, (list, tuple)) or len(texts) != m:
        raise BadRequest("texts phải là danh sách dài bằng ids")
    for t in texts:
        if t is None:
            continue
        if not isinstance(t, str):
            raise BadRequest("mỗi văn bản phải là chuỗi")
        try:
            t.encode()
        except UnicodeEncodeError:
            raise BadRequest("văn bản có ký tự không ghi được (nửa cặp UTF-16)") from None
    return list(texts)


def clean_ids(ids):
    out = list(ids)
    if not all(is_int(i) and -2 ** 63 <= i < 2 ** 63 for i in out):
        raise BadRequest("id phải là số nguyên 64 bit")
    return [int(i) for i in out]


def _option_key(x):
    """Tuỳ chọn tìm không phải kiểu JSON (tập id bị loại, mảng NumPy) -> dạng ổn định để làm khoá đệm."""
    if isinstance(x, (set, frozenset)):
        return sorted(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def _present(segs, count):
    """Các chỉ số đoạn có mặt trong segs."""
    if count == 1:
        return (0,) if len(segs) else ()
    return np.flatnonzero(np.bincount(segs, minlength=count))


def exact_dot(rows, q64, step=32):
    """Tích vô hướng float64 của từng hàng với q64, cộng lần lượt theo chiều (đúng như tests/reference.py).

    Không dùng BLAS: nó cộng theo thứ tự tuỳ vị trí hàng, vector trùng nhau sẽ lệch 1 ulp và thứ tự (điểm, id)
    đổi theo cách chia đoạn. Ở đây ma trận được chuyển vị để NumPy cộng dồn từng chiều cho cả cụm `step` hàng một
    lúc (nhanh hơn cumsum từng hàng 2-5 lần). Luôn để ít nhất 2 cột: còn 1 cột thì NumPy cộng theo cặp."""
    out = np.empty(len(rows), np.float64)
    buf = np.zeros((len(q64), max(2, min(step, len(rows)))))
    for lo in range(0, len(rows), step):
        part = rows[lo:lo + step]
        np.multiply(part.T, q64[:, None], out=buf[:, :len(part)], dtype=np.float64)
        out[lo:lo + len(part)] = np.add.reduce(buf, axis=0)[:len(part)]
    return out


class Query(Job):
    """Một câu hỏi đang xếp hàng, kèm trạng thái nới số ứng viên c của riêng nó."""

    def __init__(self, vec, code, bounds, k, refine, coarse=None, probe=None, *, residual=None, exclude=None,
                 rank=None, min_score=None, group=None, diversity=None):
        """residual: phần bộ lọc không đưa được vào bounds (cây của schema); exclude: tập id phải bỏ; rank:
        programs.Rank; group: (hàng cột vật lý, là cột chữ)."""
        self.q64, self.qcode, self.bounds, self.k, self.refine = vec.astype(np.float64), code, bounds, k, refine
        self.probe, self.probed = probe, None       # probed: tập cụm được quét (None: mọi đoạn)
        self.residual, self.exclude, self.rank = residual, exclude, rank
        self.code = None if residual is None else S.compile_filter(residual)
        self.skip = {}                              # id(đoạn) -> các hàng bị loại, tính lúc quét
        self.min_score, self.group, self.diversity = min_score, group, diversity
        self.bits = None
        self.graph = None                           # độ dài danh sách khi xin tìm qua đồ thị (gần đúng)
        if coarse is not None:                      # chỉ mục 1 bit: lấy đúng một lượt `coarse` hàng, không nới
            self.bits = K.query_bits(code)
            self.first = self.c_max = max(coarse, k)
        elif group is not None or diversity is not None:
            want, limit = max(TARGET, 4 * k), max(GROUP_C_MAX, k)
            self.c_max = limit if refine else min(want, limit)
            self.first = min(want, self.c_max)
        else:
            self.c_max = max(C_MAX if refine else TARGET, k)
            self.first = max(TARGET, k)
        self.reset()

    def reset(self):
        """Về trạng thái chưa quét (khi phải chạy lại câu này một mình)."""
        self.c = self.first
        self.score = np.empty(0, np.float64)        # độ giống float của tiền tố ứng viên đã chấm lại
        self.value = np.empty(0, np.float64)        # điểm của chương trình trên cùng tiền tố đó
        self.pending = None                         # (phần ứng viên, cột lúc quét): luồng người hỏi tự chốt
        self.out = []

    def post(self, seg):
        """Phần việc riêng của câu này trên đoạn sau lượt chấm chung (xem GpuKernels._narrow), None nếu không có."""
        skip = self.skip.get(id(seg))
        if self.code is None and skip is None and self.rank is None:
            return None
        return self.code, skip, self.rank


def _read_rows(path, dim, rows):
    """Đọc thử các hàng vector (bỏ dữ liệu) để hệ điều hành nạp chúng vào bộ nhớ đệm; nhiều luồng đọc cùng lúc."""
    size = 4 * dim
    buf = bytearray(size)
    with open(path, "rb", buffering=0) as f:
        for r in rows:
            f.seek(int(r) * size)
            f.readinto(buf)


def covers(ask, seg):
    """Câu hỏi có xét đoạn này không (probe chỉ xét các cụm đã chọn; đoạn chưa thuộc cụm nào thì luôn xét)."""
    return ask.probed is None or seg.part is None or seg.part in ask.probed


def _read_ns(path, dim, row):
    """Đọc một hàng vector, trả về số ns đã tốn (hàng nằm trong bộ nhớ đệm: vài µs; phải xuống SSD: hàng chục µs trở lên)."""
    size = 4 * dim
    buf = bytearray(size)
    with open(path, "rb", buffering=0) as f:
        f.seek(int(row) * size)
        t = time.perf_counter_ns()
        f.readinto(buf)
        return time.perf_counter_ns() - t


def _resident(wanted):
    """Các hàng cần đã nằm trong bộ nhớ đệm hệ điều hành? Đọc thử vài hàng rải đều; chỉ cần một hàng chậm là coi như chưa.

    Khi đã nằm sẵn thì đẩy việc cho 16 luồng chỉ tốn thêm (giành GIL, ~1 ms mỗi câu) mà không làm ấm thêm gì."""
    probes = [(path, dim, rows[len(rows) // 2]) for path, dim, rows in wanted if len(rows)][:PREFETCH_PROBES]
    return all(_read_ns(*probe) < COLD_READ_NS for probe in probes)


def prefetch_rows(wanted):
    """wanted: [(đường dẫn tệp, dim, các hàng)]. Chỉ làm ấm bộ nhớ đệm: không đổi byte nào, nên điểm chấm lại giống hệt."""
    global _prefetcher
    n = sum(len(r) for _, _, r in wanted)
    if n < PREFETCH_ROWS or _resident(wanted):
        return
    if _prefetcher is None:
        _prefetcher = ThreadPoolExecutor(PREFETCH_THREADS, "synvec-prefetch")
    jobs = []
    for path, dim, rows in wanted:
        step = max(1, -(-len(rows) // PREFETCH_THREADS))
        jobs += [_prefetcher.submit(_read_rows, path, dim, rows[i:i + step]) for i in range(0, len(rows), step)]
    for j in jobs:
        j.result()


if os.name == "nt":
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.FlushViewOfFile.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    _kernel32.FlushViewOfFile.restype = ctypes.c_int


def _flush_view(vec):
    """Đẩy các trang đã ghi qua memmap xuống tệp. Trên Windows mmap.flush của Python giữ GIL suốt lúc ghi đĩa, tức là
    mọi câu tìm đứng hình cả giây; lời gọi qua ctypes thì nhả GIL."""
    if os.name != "nt":
        vec.flush()
    elif not _kernel32.FlushViewOfFile(vec.ctypes.data, vec.nbytes):
        raise ctypes.WinError(ctypes.get_last_error())


PACK_AHEAD_ROWS = 2048
_pack_pool = None
_pack_pool_lock = threading.Lock()


def _packer():
    global _pack_pool
    with _pack_pool_lock:
        if _pack_pool is None:
            _pack_pool = ThreadPoolExecutor(2, "synvec-pack")
        return _pack_pool


class Segment:
    """Một đoạn chỉ mục. Đoạn cuối lớn dần (gấp đôi) tới segment_rows; bộ sưu tập nhỏ không chiếm chỗ của đoạn đầy."""

    def __init__(self, path, cap, dim, words, ncols, fresh):
        # dài hơn là bình thường: đoạn đã nới sau ảnh chụp rồi sập; các hàng trong ảnh chụp vẫn nguyên
        if not fresh and (not path.exists() or path.stat().st_size < 4 * cap * dim):
            raise ValueError(f"tệp vector {path.name} thiếu hoặc bị cụt")
        self.path, self.cap, self.dim, self.used = path, cap, dim, 0
        self.sealed = False                                 # đóng lại (lúc dọn): ghi mới sang đoạn khác
        self.ids = np.full(cap, -1, np.int64)
        self.cols = np.zeros((ncols + 1, cap), np.int32)     # hàng 0 = còn sống (1/0)
        self.codes = np.zeros((words, cap), np.uint32)
        self.vec = np.memmap(path, np.float32, mode="w+" if fresh else "r+", shape=(cap, dim))
        self.d_codes = self.d_cols = self.d_scores = None   # có giá trị khi đoạn nằm sẵn trên card
        self.d_vec = None                                   # vector float32 trên card, khi hạn mức còn chỗ
        self.placed_bytes = 0
        self.bits = None                                    # chỉ mục 1 bit, dựng ở lần tìm nén đầu tiên
        self.d_bits = self.d_bcols = self.d_bscores = None  # và bản trên card của nó
        self.bit_bytes = 0
        self.zone = None            # [cột, (min, max)] trên mọi hàng đã ghi (kể cả đã chết): bộ lọc ngoài biên thì bỏ đoạn
        self.part = None            # giá trị chia nhóm hoặc số hiệu cụm của đoạn (None: đoạn chung)
        self.heat = 0.0             # mức hay được quét (giảm dần): đoạn nóng được ưu tiên chỗ trên card

    def widen(self, cols):
        """Mở biên theo cột mới ghi, dạng [cột, hàng]."""
        if cols.shape[1]:
            lo, hi = cols.min(axis=1).astype(np.int64), cols.max(axis=1).astype(np.int64)
            if self.zone is None:
                self.zone = np.stack((lo, hi), axis=1)
            else:
                np.minimum(self.zone[:, 0], lo, out=self.zone[:, 0])
                np.maximum(self.zone[:, 1], hi, out=self.zone[:, 1])

    def refresh_zone(self):
        self.zone = None
        self.widen(self.cols[1:, :self.used])

    def may_match(self, bounds):
        """Có thể có hàng thoả bộ lọc (bounds [ncols+1, 2])? False thì chắc chắn không có."""
        z = self.zone
        return z is None or bool(((z[:, 0] <= bounds[1:, 1]) & (z[:, 1] >= bounds[1:, 0])).all())

    def grow(self, cap):
        """Nới sức chứa (đoạn phải đang không nằm trên card). Giữ nguyên các hàng đã có."""
        size = 4 * cap * self.dim
        with open(self.path, "r+b") as f:
            if os.fstat(f.fileno()).st_size < size:
                if os.name == "nt":             # CreateFileMapping tự nới tệp; truncate trên Windows ghi số 0 thật
                    mmap.mmap(f.fileno(), size).close()
                else:
                    f.truncate(size)
        # Không flush và không bỏ ánh xạ cũ trước: trang đã ghi vẫn thuộc tệp, ảnh chụp flush + fsync sau. Hàm này
        # chạy khi đang giữ khoá chỉ mục nên mọi câu tìm chờ nó.
        vec = np.memmap(self.path, np.float32, mode="r+", shape=(cap, self.dim))
        u = self.used
        ids, cols, codes = self.ids, self.cols, self.codes
        self.ids = np.full(cap, -1, np.int64)
        self.ids[:u] = ids[:u]
        self.cols = np.zeros((cols.shape[0], cap), np.int32)
        self.cols[:, :u] = cols[:, :u]
        self.codes = np.zeros((codes.shape[0], cap), np.uint32)
        self.codes[:, :u] = codes[:, :u]
        if self.bits is not None:
            bits, self.bits = self.bits, np.zeros((self.bits.shape[0], cap), np.uint32)
            self.bits[:, :u] = bits[:, :u]
        self.vec, self.cap = vec, cap

    def flush(self):
        """Đẩy vector đã ghi qua memmap xuống tệp. Gọi được khi không giữ khoá chỉ mục."""
        vec = self.vec                                      # nới trong lúc flush chỉ thay ánh xạ, không phải chờ
        if vec is None:
            raise Unavailable(f"tệp vector {self.path.name} không còn mở")
        _flush_view(vec)

    def ensure_bits(self):
        if self.bits is None:
            bits = np.zeros((-(-self.codes.shape[0] // 8), self.cap), np.uint32)
            bits[:, :self.used] = K.pack_bits(self.codes[:, :self.used])
            self.bits = bits

    def close(self):
        if self.vec is not None:
            _flush_view(self.vec)
            self.vec = None

    def discard(self):
        """Bỏ ánh xạ của đoạn sắp bị xoá tệp: không flush."""
        self.vec = None


def diverse(vectors, value, k, weight):
    """Chọn k hàng vừa điểm cao vừa khác nhau (MMR): mỗi bước lấy hàng có (1 - weight) * điểm - weight * độ giống lớn
    nhất với các hàng đã chọn là cao nhất; hàng đầu là hàng điểm cao nhất. vectors xếp sẵn theo điểm giảm. Trả chỉ
    số theo thứ tự chọn."""
    value = np.clip(value, -1e300, 1e300)
    free = np.ones(len(value), bool)
    chosen, near = [0], None
    free[0] = False
    while len(chosen) < min(k, len(value)):
        last = exact_dot(vectors, np.asarray(vectors[chosen[-1]], np.float64))
        near = last if near is None else np.maximum(near, last)
        left = np.flatnonzero(free)
        chosen.append(int(left[np.argmax((1.0 - weight) * value[left] - weight * near[left])]))
        free[chosen[-1]] = False
    return chosen


MAX_GROUP_ROWS = 4096      # số hàng nhiều nhất gom vào một giao dịch ghi; lô lớn hơn đi một mình


class _Write:
    """Một lời gọi upsert đang chờ tới lượt ghi."""

    def __init__(self, ids, v, cols, texts, keep, ttl_s):
        self.ids, self.v, self.cols, self.texts, self.keep, self.ttl_s = ids, v, cols, texts, keep, ttl_s
        self.done, self.seq, self.error = False, None, None

    def part(self, c):
        return self.ids, self.v, c, self.texts, self.keep


def _node_data(segments, nodes):
    """id và mã [words, n] của các nút đồ thị; nodes[i]: vị trí các nút trong segments[i]."""
    ids = np.concatenate([s.ids[p] for s, p in zip(segments, nodes)])
    codes = np.concatenate([s.codes[:, p] for s, p in zip(segments, nodes)], axis=1)
    return ids, np.ascontiguousarray(codes)


def _node_check(ids, codes):
    return [crc32_of(memoryview(a).cast("B")) for a in (ids, codes)]


def _crc_write(f, data, crc):
    f.write(data)
    return zlib.crc32(data, crc)


CRC_BLOCK = 4 << 20        # byte mỗi khối khi tính CRC32 song song (zlib nhả GIL, các khối ghép bằng crc32_combine)
CRC_WORKERS = 8


def crc32_of(view, workers=CRC_WORKERS):
    """CRC32 của view (memoryview byte), kết quả bằng zlib.crc32(view); khối lớn chia cho nhiều luồng."""
    n = len(view)
    if workers <= 1 or n < 2 * CRC_BLOCK:
        return zlib.crc32(view)
    parts = [view[i:i + CRC_BLOCK] for i in range(0, n, CRC_BLOCK)]
    with ThreadPoolExecutor(workers) as pool:
        sums = list(pool.map(zlib.crc32, parts))
    crc = sums[0]
    for part, c in zip(parts[1:], sums[1:]):
        crc = crc32_combine(crc, c, len(part))
    return crc


class Collection:
    def __init__(self, db, folder, name):
        """Mở bộ sưu tập đã có cấu hình trong folder/data.db."""
        from .store import Store
        self.db, self.dir, self.name = db, Path(folder), name
        self.segments = []
        self.store = Store(self.dir / "data.db")
        try:
            self._load()
        except BaseException:
            self._drop_index()                 # để người gọi còn xoá được thư mục (Windows giữ tệp đang mở)
            self.store.close()
            raise

    def _load(self):
        self.meta = self.store.get_meta()
        if "dim" not in self.meta:
            raise BadRequest(f"Bộ sưu tập {self.name} chưa có cấu hình")
        self.dim = int(self.meta["dim"])
        self.schema = S.Schema.from_meta(self.meta)
        self.columns = self.schema.spec                     # như lúc tạo: tên, hoặc {"name", "type"[, "max"]}
        self.ncols = len(self.schema.physical)              # số cột int32 thật trên mỗi hàng
        self.label_ids, self.label_names, self.next_label = {}, {}, 1
        self._learn_labels(self.store.labels())
        self.compiled = {}                                  # tên chương trình điểm -> (mã, Program đã dịch)
        self.words = -(-self.dim // 4)
        if self.dim > K.MAX_DIM:
            raise BadRequest(f"bộ sưu tập {self.name} có {self.dim} chiều, quá mức {K.MAX_DIM}")
        self.seg_rows = int(self.meta.get("segment_rows", self.db.segment_rows))
        by = self.meta.get("partition_by")
        if by is not None and by not in self.schema.columns:
            raise BadRequest(f"bộ sưu tập {self.name} chia nhóm theo cột {by} không có trong lược đồ")
        self.part_col = None if by is None else self.schema.columns[by].row
        self.clusters = clusters.decode(self.meta.get("clusters"), self.dim)      # None hoặc (mã, tâm [n, dim])
        self.open = {}                         # giá trị chia nhóm -> chỉ số đoạn đang nhận ghi
        self.answers = self.skipped = self.swaps = 0
        # thứ tự lấy khoá: maint -> wlock -> lock -> khoá card
        self.maint = threading.RLock()         # ảnh chụp, dọn, đóng: chạy lần lượt
        self.wlock = threading.Lock()          # người ghi: giữ thứ tự seq giữa SQLite và chỉ mục
        self.turn = threading.Condition()      # hàng chờ của upsert: một luồng ghi cho cả nhóm đang chờ
        self.queue, self.leading = deque(), False
        self.lock = threading.RLock()          # chỉ mục: tìm, áp thay đổi, chốt dọn
        self.closed = False
        self.stale = None                      # lý do chỉ mục đang lệch kho (None: khớp)
        self.idle = threading.Condition()      # chờ hết người đọc kho (changes) trước khi đóng kho
        self.readers = 0
        self.combiner = Combiner(self.lock, self._answer, self.db.max_batch, self._after)
        self.where = {}
        self.gen = 0
        self.dead = 0
        self.applied_seq = 0
        self.version = 0                       # tăng mỗi khi chỉ mục hoặc cấu hình đổi: đệm kết quả dựa vào đây
        self.cache = ResultCache(self.db.result_cache)
        self.snap_seq = 0
        self.recovery = {}
        self.compacting = None                 # danh sách id bị đụng trong lúc dọn
        self.graph = None                      # chỉ mục đồ thị trên card (graph.py): build_graph hoặc nạp từ đĩa
        self.graph_save_error = None
        self._open_index()

    def _check_open(self):
        """Gọi khi đang giữ maint, wlock hoặc lock (close lấy cả ba)."""
        if self.closed:
            raise BadRequest(f"bộ sưu tập {self.name} đã đóng hoặc đã xoá")
        if self.stale:
            raise Unavailable(f"chỉ mục của {self.name} đang chờ dựng lại ({self.stale}); thử lại")

    @contextmanager
    def _mutating(self):
        """Đổi chỉ mục (gọi dưới self.lock): đổi dở dang thì đánh dấu để dựng lại, không trả lời bằng chỉ mục thiếu."""
        try:
            yield
        except BaseException as e:
            self.stale = f"lỗi giữa lúc đổi chỉ mục: {e!r}"
            K.log(self.name, self.stale, "-> sẽ dựng lại từ kho")
            raise
        finally:
            self.version += 1

    def _heal(self):
        """Dựng lại chỉ mục đang lệch kho. Gọi khi không giữ khoá nào (maint đứng đầu thứ tự khoá)."""
        if not self.stale:
            return
        with self.maint, self.lock:
            if self.stale and not self.closed:
                self._drop_index()
                self._open_index()
                self.stale = None

    # ---------- cấu hình ----------
    @property
    def scale(self):
        return self.meta.get("scale")

    @property
    def read_only(self):
        return bool(self.meta.get("replica_of"))

    def info(self):
        with self.lock:
            used = sum(s.used for s in self.segments)
            resident = sum(1 for s in self.segments if s.d_codes is not None)
            bit_resident = sum(1 for s in self.segments if s.d_bits is not None)
            vectors = sum(1 for s in self.segments if s.d_vec is not None)
            return dict(vector_segments=vectors,
name=self.name, dim=self.dim, columns=self.columns, normalize=bool(self.meta.get("normalize")),
                        ttl=self.schema.ttl, programs=sorted(self.meta.get("programs") or {}),
                        scale=self.scale, rows=used - self.dead, slots=used, dead=self.dead, seq=self.applied_seq,
                        snapshot_seq=self.snap_seq, segments=len(self.segments), segment_rows=self.seg_rows,
                        resident_segments=resident, searches=self.combiner.jobs + self.cache.hits, scans=self.combiner.batches,
                        replica_of=self.meta.get("replica_of"), recovery=self.recovery, stale=self.stale,
                        partition_by=self.meta.get("partition_by"), skipped_scans=self.skipped, swaps=self.swaps,
                        embedder=self.meta.get("embedder"), resident_bit_segments=bit_resident,
                        clusters=0 if self.clusters is None else len(self.clusters[1]),
                        cpu_scan="numpy" if native.load() is None else "native", result_cache=self.cache.stats(),
                        graph=self._graph_info())

    # ---------- chỉ mục đồ thị (gần đúng) ----------
    def _graph_info(self):
        """None: chưa có đồ thị. new_rows: hàng ghi sau khi dựng (được chấm thẳng); usable False: phải dựng lại."""
        if self.graph is None:
            return None
        tail = self.graph.tail(self.segments)
        return dict(rows=self.graph.n, new_rows=None if tail is None else len(tail[1]), usable=tail is not None,
                    card_mb=self.graph.nbytes >> 20, saved=self.graph_save_error is None,
                    save_error=self.graph_save_error)

    def build_graph(self):
        """Dựng (lại) chỉ mục đồ thị trên card để tìm với `graph=` nhanh hơn, GẦN ĐÚNG; mặc định tìm vẫn chính xác.
        Cần card; thời gian tăng theo bình phương số hàng (1 triệu hàng 768 chiều: khoảng 2-3 phút trên RTX 4070).
        Đồ thị được ghi xuống đĩa, mở lại không phải dựng. Ghi và tìm vẫn chạy trong lúc dựng."""
        if self.db.gpu is None:
            raise BadRequest("chỉ mục đồ thị cần card NVIDIA")
        self._heal()
        with self.maint:                        # không cho dọn / đóng chen vào giữa lúc dựng
            with self.lock:
                self._check_open()
                segments = list(self.segments)
                used = [s.used for s in segments]
                live = [np.flatnonzero(s.cols[0, :u] == 1) for s, u in zip(segments, used)]
                n = sum(len(p) for p in live)
                if n <= G.KNN:
                    raise BadRequest(f"cần hơn {G.KNN} hàng mới dựng được đồ thị")
                seg = np.repeat(np.arange(len(segments), dtype=np.int32), [len(p) for p in live])
                ids, codes = _node_data(segments, live)
                built = G.Graph(segments, used, seg, np.concatenate(live), self.words)
                self._forget_graph()            # bỏ đồ thị cũ trước; trong lúc dựng thì tìm chính xác
            edges = self.db.build_graph(built, codes)
            error = self._save_graph(built, edges, _node_check(ids, codes))
            with self.lock:
                self.graph_save_error = error
                self.graph = built
                self.version += 1               # kết quả đã đệm theo đường chính xác được tính lại
                return self._graph_info()

    def drop_graph(self):
        with self.maint, self.lock:
            self._check_open()
            self._forget_graph()
            self.version += 1

    def _drop_graph(self):
        """Nhả đồ thị trên card, giữ tệp cho lần mở sau. Gọi dưới self.lock."""
        if self.graph is not None:
            self.db.free_graph(self.graph)
            self.graph = None

    def _forget_graph(self):
        """Bỏ hẳn đồ thị: cả trên card lẫn trên đĩa. Gọi dưới self.lock."""
        self._drop_graph()
        (self.dir / "graph.bin").unlink(missing_ok=True)

    def _save_graph(self, built, edges, check):
        """Ghi đồ thị xuống đĩa (gọi khi giữ maint). Trả None, hoặc lý do không ghi được: đồ thị vẫn dùng được."""
        try:
            # chụp trước: vị trí các nút chỉ chắc chắn còn nguyên sau khi mở lại nếu ảnh chụp đã chứa chúng
            if not self.stale and self.applied_seq > self.snap_seq:
                self._write_snapshot()
            tmp = self.dir / "graph.tmp"
            with open(tmp, "wb") as f:
                G.dump(f, built, edges, check)
                f.flush()
                os.fsync(f.fileno())
            replace_file(tmp, self.dir / "graph.bin")
            _fsync_dir(self.dir)
        except OSError as e:
            K.log(self.name, f"không ghi được đồ thị: {e}")
            return str(e)
        return None

    def _load_graph(self):
        """Nạp đồ thị đã ghi (gọi dưới self.lock, sau khi phát lại kho). Trả câu báo tình trạng cho recovery."""
        if self.db.gpu is None:
            return "không có card: giữ tệp, chưa nạp"
        path = self.dir / "graph.bin"
        try:
            h, seg, pos, edges = G.parse(path.read_bytes())
            used = h["used"]
            segments = self.segments[:len(used)]
            if h["words"] != self.words or len(segments) < len(used) or any(s.used < u for s, u in zip(segments, used)):
                raise ValueError("đồ thị không khớp các đoạn")
            nodes = np.split(pos, np.cumsum(np.bincount(seg, minlength=len(used)))[:-1])
            for s, u, p in zip(segments, used, nodes):
                if not np.isin(np.flatnonzero(s.cols[0, :u] == 1), p).all():
                    raise ValueError("có hàng không nằm trong đồ thị")
            ids, codes = _node_data(segments, nodes)
            if _node_check(ids, codes) != h["check"]:
                raise ValueError("dữ liệu các nút đã khác lúc dựng")
            built = G.Graph(segments, used, seg, pos, self.words)
            if built.tail(self.segments) is None:
                raise ValueError("quá nhiều hàng mới")
            self.db.load_graph(built, codes, edges)
        except (ValueError, KeyError) as e:
            K.log(self.name, f"bỏ đồ thị đã lưu: {e}")
            path.unlink()
            return f"bỏ đồ thị đã lưu, cần dựng lại: {e}"
        except (BadRequest, OSError) as e:          # card hết chỗ, lỗi đọc đĩa: tệp vẫn tốt, để lần mở sau
            K.log(self.name, f"chưa nạp được đồ thị: {e}")
            return f"chưa nạp được đồ thị: {e}"
        self.graph, self.graph_save_error = built, None
        return "đã nạp"

    def _answer_graph(self, batch):
        """Trả lời qua đồ thị (gọi dưới self.lock); trả các câu phải đi đường chính xác."""
        tail = None if self.graph is None else self.graph.tail(self.segments)
        if tail is None:
            if self.graph is not None:          # đoạn đã bị thay hoặc quá nhiều hàng mới: đồ thị hết dùng được
                try:
                    self._forget_graph()
                except OSError as e:            # không làm hỏng câu tìm; tệp cũ sẽ bị loại khi đối chiếu lúc mở
                    K.log(self.name, f"chưa xoá được tệp đồ thị: {e}")
            return batch
        g, (tail_seg, tail_pos) = self.graph, tail
        cols = [s.cols for s in self.segments]
        rest = []
        ready = []                              # (câu, đoạn, vị trí, id) của ứng viên còn lại
        for size in sorted({a.graph for a in batch}):
            asks = [a for a in batch if a.graph == size]
            found = self.db.search_graph(g, np.stack([a.qcode for a in asks]), size)
            for ask, nodes in zip(asks, found):
                nodes = nodes[nodes >= 0]
                segs = np.concatenate((g.seg[nodes], tail_seg))
                pos = np.concatenate((g.pos[nodes], tail_pos))
                keep, ids = np.ones(len(pos), bool), np.empty(len(pos), np.int32)
                for s in _present(segs, len(self.segments)):
                    at = slice(None) if len(self.segments) == 1 else np.flatnonzero(segs == s)
                    p = pos[at]
                    ids[at] = self.segments[s].ids[p]
                    keep[at] = cols[s][0, p] == 1                  # hàng đã xoá hoặc bị ghi đè
                    skip = ask.skip.get(id(self.segments[s]))
                    if skip is not None:
                        keep[at] &= ~np.isin(p, skip)
                if int(keep.sum()) < min(ask.k, len(self.where)):   # xoá / loại quá nhiều: đồ thị không đủ kết quả
                    rest.append(ask)
                    continue
                ask.c = ask.c_max = int(keep.sum())
                ready.append((ask, segs[keep], pos[keep], ids[keep]))
        scores = self._graph_scores(ready)
        for i, (ask, segs, pos, ids) in enumerate(ready):
            if scores is None:                  # vector không nằm trên card: chấm lại trên máy, ngay dưới khoá
                self._settle(ask, cols, pos, ids, segs)
            else:                               # đã có điểm: người hỏi tự chốt ngoài khoá như đường chính xác
                ask.pending = ([(pos, np.zeros(len(pos), np.int32), ids, segs, scores[i])], cols)
        return rest

    def _graph_scores(self, ready):
        """Điểm float64 card chấm cho ứng viên đồ thị của từng câu, theo đúng thứ tự ứng viên; None nếu có đoạn
        cần đến mà vector không trên card."""
        if not ready or any(self.segments[s].d_vec is None
                            for s in _present(np.concatenate([r[1] for r in ready]), len(self.segments))):
            return None
        q64 = np.stack([ask.q64 for ask, *_ in ready])
        out = [np.empty(len(pos)) for _, _, pos, _ in ready]
        for s in _present(np.concatenate([r[1] for r in ready]), len(self.segments)):
            at = [np.flatnonzero(segs == s) for _, segs, _, _ in ready]
            got = self.db.rerank_rows(self.segments[s], [r[2][a] for r, a in zip(ready, at)], q64)
            if got is None:
                return None
            for score, a, values in zip(out, at, got):
                score[a] = values
        return out

    # ---------- kiểm tra đầu vào ----------
    def _clean_vectors(self, vecs):
        v = np.asarray(vecs, np.float32)
        if v.ndim == 1:
            v = v[None]
        if v.ndim != 2 or v.shape[1] != self.dim:
            raise BadRequest(f"vector phải có {self.dim} chiều")
        if not np.isfinite(v).all():
            raise BadRequest("vector có NaN hoặc vô cực")
        if self.meta.get("normalize"):
            # float64: bình phương của số rất lớn/rất nhỏ tràn float32, vector thành toàn 0
            norm = np.linalg.norm(v.astype(np.float64), axis=1, keepdims=True)
            if (norm == 0).any():
                raise BadRequest("không chuẩn hoá được vector toàn 0")
            v = (v / norm).astype(np.float32)
        return np.ascontiguousarray(v)

    def _now(self):
        return time.time()

    def _learn_labels(self, pairs):
        for i, name in pairs:
            self.label_names[int(i)] = name
            self.label_ids[name] = int(i)
            self.next_label = max(self.next_label, int(i) + 1)

    def _label_id(self, name):
        """Số của một nhãn trong câu hỏi; nhãn chưa từng ghi không khớp hàng nào."""
        return self.label_ids.get(name, S.UNKNOWN)

    def _encode(self, rows_cols, m, ttl_s, new=None):
        """Cột của một lô ghi -> (int32[m, ncols], nhãn mới [(số, chuỗi)]). Gọi dưới self.wlock; nhãn mới chỉ được
        nhớ (_learn_labels) sau khi đã ghi bền. new: nhãn mới của các lô đứng trước trong cùng giao dịch, được thêm
        nhãn của lô này vào."""
        new = {} if new is None else new

        def label_of(name):
            i = self.label_ids.get(name)
            if i is None:
                i = new.get(name)
                if i is None:
                    i = new[name] = self.next_label + len(new)
            return i

        out = self.schema.encode(rows_cols, m, label_of, ttl_s, self._now())
        return out, [(i, name) for name, i in new.items()]

    def labels_of(self, rows):
        """{số: nhãn} mà các dòng thay đổi (dạng của changes()) dùng tới, để gửi cho bản sao."""
        physical = [r for c in self.schema.columns.values() if c.type != "int" for r in range(c.row, c.row + c.width)]
        used = set()
        for row in rows:
            if physical and row[4] is not None:
                used.update(np.frombuffer(row[4], "<i4")[physical].tolist())
        # người ghi commit SQLite rồi mới nhớ nhãn (_learn_labels) dưới wlock; không chờ wlock thì changes() chạy xen
        # giữa hai bước đó sẽ thấy hàng nhưng bỏ sót nhãn của nó, và bản sao mất nhãn đó mãi mãi
        with self.wlock:
            return {i: self.label_names[i] for i in used if i in self.label_names}

    def _tree(self, flt):
        tree = self.schema.parse(flt)
        return None if tree is None else S.bind(tree, self._label_id)

    def _split(self, tree):
        """Cây bộ lọc -> (bounds [ncols+1, 2], phần còn lại | None); (None, None): chắc chắn không hàng nào thoả.
        Bộ có ttl luôn kèm điều kiện chưa hết hạn."""
        extra = []
        if self.schema.ttl:
            extra = [(self.ncols - 1, int(self._now() - S.TTL_EPOCH) + 1, S.NEVER)]
        return S.split(tree, self.ncols, extra)

    def _alive_at(self, rid, now):
        """(đoạn, hàng) của id nếu còn sống và chưa hết hạn; gọi dưới self.lock."""
        at = self.where.get(rid)
        if at is None or (self.schema.ttl and self.segments[at[0]].cols[self.ncols, at[1]] <= now - S.TTL_EPOCH):
            return None
        return at

    # ---------- chương trình điểm ----------
    def _program(self, name):
        source = (self.meta.get("programs") or {}).get(name) if isinstance(name, str) else None
        if source is None:
            raise BadRequest(f"không có chương trình {name}")
        known = self.compiled.get(name)
        if known is None or known[0] != source:
            known = self.compiled[name] = (source, P.Program(source, self.schema))
        return known[1]

    def set_program(self, name, source):
        """Đăng ký (hoặc thay) một chương trình điểm; dịch ngay nên lỗi báo ở đây. Trả tên và kiểu các tham số."""
        if not isinstance(name, str) or not PROGRAM_NAME.fullmatch(name):
            raise BadRequest("tên chương trình chỉ gồm chữ, số, '_' hoặc '-' (1-64 ký tự)")
        if self.read_only:
            raise BadRequest("bản sao chỉ đọc")
        program = P.Program(source, self.schema)
        with self.lock:
            self._check_open()
            known = dict(self.meta.get("programs") or {})
            if name not in known and len(known) >= MAX_PROGRAMS:
                raise BadRequest(f"tối đa {MAX_PROGRAMS} chương trình mỗi bộ sưu tập")
            known[name] = program.source
            self.set_meta(programs=known)
            self.compiled[name] = (program.source, program)
        return dict(name=name, args=dict(program.args))

    def drop_program(self, name):
        if self.read_only:
            raise BadRequest("bản sao chỉ đọc")
        with self.lock:
            self._check_open()
            known = dict(self.meta.get("programs") or {})
            if not isinstance(name, str) or known.pop(name, None) is None:
                raise KeyError(f"không có chương trình {name}")
            self.set_meta(programs=known)
            self.compiled.pop(name, None)

    def programs(self):
        """{tên: {source, args}}."""
        with self.lock:
            self._check_open()
            return {name: self._program(name).describe() for name in sorted(self.meta.get("programs") or {})}

    def replace_programs(self, sources):
        """Bản sao: dùng đúng bộ chương trình của máy chủ."""
        with self.lock:
            self._check_open()
            if dict(sources or {}) != (self.meta.get("programs") or {}):
                self.set_meta(programs=dict(sources or {}))
                self.compiled = {}

    # ---------- ghi ----------
    def upsert(self, ids, vecs, cols=None, texts=None, ttl_s=None):
        """texts: văn bản đi kèm từng vector (chỉ lưu, không lập chỉ mục); ghi đè một id mà không kèm thì bỏ văn bản cũ.
        ttl_s: số giây sống (một số cho cả lô hoặc danh sách), chỉ cho bộ tạo với ttl; không đưa thì không hết hạn.
        Các lời gọi đến cùng lúc được ghi chung một giao dịch (một lần fsync); trả về khi đã ghi bền và tìm thấy được."""
        if self.read_only:
            raise BadRequest("bản sao chỉ đọc")
        ids = clean_ids(ids)
        if not ids and not len(vecs):                           # lô rỗng: không có gì để chốt thang 8 bit
            return dict(written=0, seq=self.store.seq)
        v = self._clean_vectors(vecs)
        if len(ids) != len(v):
            raise BadRequest("số id khác số vector")
        texts = clean_texts(texts, len(v))
        last = {rid: i for i, rid in enumerate(ids)}            # id lặp trong một lô: bản cuối thắng
        keep = sorted(last.values())
        self._heal()
        req = _Write(ids, v, cols, texts, keep, ttl_s)
        self._submit(req)
        if req.error is not None:
            raise req.error
        return dict(written=len(keep), seq=req.seq)

    def _submit(self, req):
        """Xếp req vào hàng rồi chờ tới khi có luồng ghi xong nó; không ai đang ghi thì chính luồng này ghi."""
        with self.turn:
            self.queue.append(req)
        try:
            while True:
                with self.turn:
                    self.turn.wait_for(lambda: req.done or not self.leading)
                    if req.done:
                        return
                    self.leading = True
                try:
                    with self.wlock:                            # lấy nhóm sau khi có wlock: ai đến trong lúc chờ cũng kịp
                        self._write_group(self._next_group())
                finally:
                    with self.turn:
                        self.leading = False
                        self.turn.notify_all()
        except BaseException:
            with self.turn:                                     # bị ngắt khi còn trong hàng: không để lại việc vô chủ
                if req in self.queue:
                    self.queue.remove(req)
            raise

    def _next_group(self):
        """Các lời gọi đầu hàng ghi chung được một giao dịch: theo thứ tự đến, dừng trước lời gọi đụng id đã có trong
        nhóm (một lần áp chỉ nhận mỗi id một lần) hoặc làm nhóm quá lớn. Gọi dưới self.wlock."""
        with self.turn:
            group = [self.queue.popleft()]
            rows = len(group[0].keep)
            # lô đầu tiên của bộ sưu tập chốt thang 8 bit từ chính nó, nên đi một mình
            if self.scale is None or not self.queue or rows >= MAX_GROUP_ROWS:
                return group
            seen = {group[0].ids[i] for i in group[0].keep}
            while self.queue:
                nxt = self.queue[0]
                rows += len(nxt.keep)
                if rows > MAX_GROUP_ROWS:
                    break
                own = {nxt.ids[i] for i in nxt.keep}
                if not seen.isdisjoint(own):
                    break
                seen |= own
                group.append(self.queue.popleft())
            return group

    def _write_group(self, group):
        """Ghi một nhóm lời gọi upsert, đặt seq hoặc lỗi cho từng lời gọi. Gọi dưới self.wlock."""
        try:
            self._check_open()
            ready, labels = [], {}
            for req in group:
                trial = dict(labels)
                try:
                    c, _ = self._encode(req.cols, len(req.v), req.ttl_s, trial)
                except Exception as e:                          # cột sai của một lời gọi chỉ hỏng lời gọi đó
                    req.error = e
                    continue
                labels = trial
                ready.append((req, c))
            if not ready:
                return
            before = self.store.seq
            try:
                seqs = self._store_rows([req.part(c) for req, c in ready], [(i, name) for name, i in labels.items()])
            except Exception as e:
                if len(ready) == 1 or self.store.seq != before:
                    raise
                # giao dịch chung đã huỷ, chưa hàng nào được ghi: ghi lại từng lời gọi để lỗi của một bên không lây
                for req, _ in ready:
                    self._write_group([req])
                return
            for (req, _), own in zip(ready, seqs):
                req.seq = own[-1]
        except Exception as e:
            for req in group:
                if req.error is None and req.seq is None:
                    req.error = e
        finally:
            for req in group:
                if req.error is None and req.seq is None:
                    req.error = Unavailable("lượt ghi bị ngắt giữa chừng")
                req.done = True

    def _store_rows(self, parts, new_labels):
        """Ghi bền trong một giao dịch rồi áp vào chỉ mục các hàng `keep` của từng lô. parts: [(ids, vector, cột, văn
        bản, keep)], không id nào nằm ở hai lô. Trả seq các hàng của từng lô. Gọi dưới self.wlock."""
        if self.scale is None:
            self._set_scale(float(np.quantile(np.abs(parts[0][1]), 0.999)) or 1.0)
        rows = [(ids[i], v[i], c[i], texts[i]) for ids, v, c, texts, keep in parts for i in keep]
        if len(rows) >= PACK_AHEAD_ROWS:              # lô lớn: mã hoá trong lúc SQLite ghi đĩa (nó nhả GIL)
            job = _packer().submit(self._pack, rows)
            try:
                seqs, _ = self.store.write(rows, [], new_labels)
            finally:
                wait([job])
            # mã hoá lỗi thì để _apply làm lại: SQLite đã ghi rồi, lỗi phải xảy ra trong _mutating để chỉ mục tự dựng lại
            packed = None if job.exception() else job.result()
        else:
            seqs, _ = self.store.write(rows, [], new_labels)
            packed = None
        self._learn_labels(new_labels)
        with self.lock:
            self._apply([(rid, seq, False, v, c) for (rid, v, c, _), seq in zip(rows, seqs)], packed)
        out, at = [], 0
        for part in parts:
            out.append(seqs[at:at + len(part[4])])
            at += len(part[4])
        return out

    def _pack(self, rows):
        """(vector, cột, mã 8 bit) của các hàng (id, vector, cột, ...), theo đúng thứ tự. Không đụng chỉ mục."""
        vec = np.asarray(np.stack([r[1] for r in rows]), np.float32)
        cols = np.asarray(np.stack([r[2] for r in rows]), np.int32).reshape(len(rows), self.ncols)
        return vec, cols, K.pack_rows(vec, self.scale, self.words)

    def add_if_new(self, ids, vecs, min_score, cols=None, texts=None, ttl_s=None, flt=None, same=()):
        """Ghi những vector chưa có: bỏ qua hàng mà id đã tồn tại, hoặc đã có hàng giống (điểm >= min_score) trong số
        các hàng thoả flt và cùng giá trị ở các cột `same` (vd cùng người dùng). Kết quả như ghi lần lượt từng hàng,
        kể cả giữa các hàng trong cùng lô; không người ghi nào chen vào giữa lúc tìm và lúc ghi.
        Trả {"added": [id], "duplicates": {id: id đã có}, "seq"}."""
        if self.read_only:
            raise BadRequest("bản sao chỉ đọc")
        ids = clean_ids(ids)
        min_score = self._clean_score("min_score", min_score)
        if min_score is None:
            raise BadRequest("add_if_new cần min_score (ngưỡng coi là đã có)")
        if not ids and not len(vecs):
            return dict(added=[], duplicates={}, seq=self.store.seq)
        v = self._clean_vectors(vecs)
        if len(ids) != len(v):
            raise BadRequest("số id khác số vector")
        if len(set(ids)) != len(ids):
            raise BadRequest("add_if_new không nhận id lặp trong một lô")
        if not isinstance(same, (list, tuple)):
            raise BadRequest("same phải là danh sách tên cột")
        same = [self.schema.column(name) for name in same]
        if any(col.type == "tags" for col in same):
            raise BadRequest("same không dùng được cột tags; lọc bằng flt")
        texts = clean_texts(texts, len(v))
        self._heal()
        with self.wlock:
            self._check_open()
            c, new = self._encode(cols, len(v), ttl_s)
            fresh = {name: i for i, name in new}             # nhãn mới của chính lô này (chưa vào label_ids)
            tree = self.schema.parse(flt)
            base = None if tree is None else S.bind(tree, lambda name: self.label_ids.get(name, fresh.get(name, S.UNKNOWN)))
            trees = []                                    # điều kiện của hàng được coi là "trùng" với hàng i
            for i in range(len(v)):
                terms = [] if base is None else [base]
                terms += [("range", col.row, int(c[i, col.row]), int(c[i, col.row])) for col in same]
                trees.append(("and", terms) if terms else None)
            found = [None] * len(v)                          # (điểm, id) hàng giống nhất đã có trong kho
            if self.scale is not None:
                jobs, which = [], []
                for i in range(len(v)):
                    bounds, residual = self._split(trees[i])
                    if bounds is not None:
                        jobs.append(Query(v[i], K.query_code(v[i], self.scale, self.words), bounds, 1, True,
                                          residual=residual))
                        which.append(i)
                for i, hits in zip(which, self._run(jobs)):
                    if hits:
                        found[i] = (hits[0]["score"], hits[0]["id"])
            now = self._now()
            matrix = np.ones((self.ncols + 1, len(v)), np.int32)
            matrix[1:] = c.T
            with self.lock:
                exists = {rid for rid in ids if self._alive_at(rid, now) is not None}
            keep, duplicates = [], {}
            for i, rid in enumerate(ids):
                if rid in exists:
                    duplicates[rid] = rid
                    continue
                best = found[i]
                if keep:
                    fits = np.ones(len(keep), bool) if trees[i] is None else S.mask(trees[i], matrix[:, keep])
                    near = exact_dot(v[keep], v[i].astype(np.float64))
                    for j, score, ok in zip(keep, near.tolist(), fits.tolist()):
                        if ok and (best is None or (-score, ids[j]) < (-best[0], best[1])):
                            best = (score, ids[j])
                if best is not None and best[0] >= min_score:
                    duplicates[rid] = int(best[1])
                else:
                    keep.append(i)
            seqs = self._store_rows([(ids, v, c, texts, keep)], new)[0] if keep else []
        return dict(added=[ids[i] for i in keep], duplicates=duplicates, seq=seqs[-1] if seqs else self.store.seq)

    def purge_expired(self):
        """Ghi lệnh xoá cho các hàng đã hết hạn (chúng đã bị loại khỏi mọi lần tìm từ trước). Trả số hàng."""
        if not self.schema.ttl or self.read_only or self.closed or self.stale:
            return 0
        with self.wlock:
            self._check_open()
            now = int(self._now() - S.TTL_EPOCH)
            ids = []
            with self.lock:
                for seg in self.segments:
                    u = seg.used
                    dead = np.flatnonzero((seg.cols[0, :u] == 1) & (seg.cols[self.ncols, :u] <= now))
                    ids += seg.ids[dead].tolist()
                    if len(ids) >= PURGE_BATCH:
                        break
            if not ids:
                return 0
            _, gone = self.store.write([], ids)
            with self.lock:
                self._apply([(rid, seq, True, None, None) for rid, seq in gone])
        return len(gone)

    def delete(self, ids):
        if self.read_only:
            raise BadRequest("bản sao chỉ đọc")
        ids = clean_ids(ids)
        self._heal()
        with self.wlock:
            self._check_open()
            _, gone = self.store.write([], ids)
            with self.lock:
                self._apply([(rid, seq, True, None, None) for rid, seq in gone])
        return dict(deleted=len(gone), seq=self.store.seq)

    def texts(self, ids):
        """{id: văn bản} đã ghi kèm vector; id đã xoá, hết hạn hoặc không có văn bản thì không có trong kết quả."""
        ids = clean_ids(ids)
        if self.schema.ttl:
            now = self._now()
            with self.lock:
                ids = [rid for rid in ids if self._alive_at(rid, now) is not None]
        with self._reading():
            return self.store.texts(ids)

    def claim_embedder(self, fingerprint, write):
        """Mỗi bộ sưu tập chỉ nhận một mô hình tạo vector, ghi nhận khi ghi bằng văn bản lúc bộ còn trống.
        write: người gọi sắp ghi (bản sao thì không được)."""
        self._heal()
        with self.lock:
            self._check_open()
            if write and self.read_only:
                raise BadRequest("bản sao chỉ đọc")
            known = self.meta.get("embedder")
            if not self.store.seq:
                if write and known != fingerprint:
                    self.set_meta(embedder=fingerprint)
            elif known is None:
                raise BadRequest("bộ sưu tập này chứa vector không rõ mô hình nào tạo: dùng tiếp vector, "
                                 "hoặc tạo bộ mới để ghi và tìm bằng văn bản")
            elif known != fingerprint:
                raise BadRequest("bộ sưu tập này được tạo vector bằng mô hình (hoặc cách dùng mô hình) khác")

    def set_meta(self, **values):
        with self.lock:
            self.store.set_meta(**values)
            self.meta.update(values)
            self.version += 1

    def _set_scale(self, scale):
        """Thang 8 bit chung, chốt một lần: ở lô ghi đầu tiên (phân vị 99,9% của |giá trị|) hoặc theo máy chủ
        (bản sao). Giá trị vượt thang bị kẹp ở 127. Gọi dưới self.wlock."""
        self.set_meta(scale=check_scale(scale))

    def _first_cap(self, need):
        """Sức chứa cho đoạn mới: lũy thừa 2 đủ chứa `need`, ít nhất segment_rows/64 (>= 256), nhiều nhất segment_rows."""
        # gom cụm: nhiều nhóm nhỏ nên đoạn bắt đầu từ 256 hàng, không để trống nhiều
        cap = 256 if self.clusters is not None else max(256, self.seg_rows >> 6)
        while cap < need:
            cap *= 2
        return min(cap, self.seg_rows)

    def _room(self, need, part=None):
        """(đoạn, chỉ số) còn chỗ cho các hàng của nhóm `part` (nới gấp đôi hoặc tạo mới nếu đầy)."""
        si = self.open.get(part)
        seg = self.segments[si] if si is not None else None
        if seg is not None and not seg.sealed and seg.used == seg.cap and seg.cap < self.seg_rows:
            self.db.grow(seg, min(self.seg_rows, max(2 * seg.cap, self._first_cap(seg.used + need))))
        elif seg is None or seg.sealed or seg.used == seg.cap:
            seg = Segment(self.dir / f"vec_g{self.gen}_s{len(self.segments)}.f32", self._first_cap(need), self.dim,
                          self.words, self.ncols, fresh=True)
            seg.part = part
            self.db.place(seg)
            self.segments.append(seg)
            si = self.open[part] = len(self.segments) - 1
        return seg, si

    def _groups(self, cols, vec):
        """Chia các hàng mới theo cụm hoặc theo giá trị chia nhóm: [(nhóm, chỉ số hàng)]. Không chia: một nhóm None,
        chỉ số None (cả lô)."""
        if self.clusters is not None:
            labels = self.clusters[2][clusters.assign(vec, self.clusters[1])]
            return [(int(v), np.flatnonzero(labels == v)) for v in np.unique(labels)]
        if self.part_col is None:
            return [(None, None)]
        values = cols[:, self.part_col]
        order = np.argsort(values, kind="stable")
        cut = np.flatnonzero(np.diff(values[order])) + 1
        groups, own = [], {k for k in self.open if k is not None}
        for idx in np.split(order, cut):
            v = int(values[idx[0]])
            if v not in own and len(own) >= MAX_PARTS:
                v = None
            if v is not None:
                own.add(v)
            groups.append((v, idx))
        merged = {}                                  # phần dư gộp chung một nhóm None
        for part, idx in groups:
            merged.setdefault(part, []).append(idx)
        return [(part, np.sort(np.concatenate(ix))) for part, ix in merged.items()]

    def _reindex_open(self):
        """Dựng lại bảng nhóm -> đoạn nhận ghi từ các đoạn hiện có (đoạn cuối của mỗi nhóm)."""
        self.open = {seg.part: si for si, seg in enumerate(self.segments)}

    def _derive_part(self, seg):
        """Đoạn đọc từ ảnh chụp: nhóm = giá trị chung của cột chia nhóm nếu mọi hàng giống nhau."""
        seg.part = None
        if self.part_col is not None and seg.zone is not None and seg.zone[self.part_col, 0] == seg.zone[self.part_col, 1]:
            seg.part = int(seg.zone[self.part_col, 0])

    def _apply(self, changes, packed=None):
        """Áp thay đổi (id, seq, deleted, vec, cols) vào chỉ mục. Mỗi id xuất hiện nhiều nhất một lần trong một lần
        gọi (lô ghi đã bỏ id lặp; SQLite giữ một hàng cho mỗi id). packed: kết quả _pack của các hàng không xoá, nếu
        người gọi đã tính trước khi lấy khoá. Gọi dưới self.lock."""
        with self._mutating():
            self._apply_rows(changes, packed)

    def _apply_rows(self, changes, packed):
        if len({c[0] for c in changes}) != len(changes):
            raise ValueError("id lặp trong một lần áp thay đổi")
        dead_by_seg = {}
        add_ids, add_vec, add_cols = [], [], []
        for rid, seq, deleted, vec, cols in changes:
            old = self.where.pop(rid, None)
            if old is not None:
                s, p = old
                self.segments[s].cols[0, p] = 0
                dead_by_seg.setdefault(s, []).append(p)
                self.dead += 1
            if self.compacting is not None:
                self.compacting.add(rid)
            if not deleted:
                add_ids.append(rid)
                add_vec.append(vec)
                add_cols.append(cols)
            self.applied_seq = max(self.applied_seq, int(seq))
        fresh = []                                   # (đoạn, hàng đầu, số hàng)
        n = len(add_ids)
        if n:
            ids = np.array(add_ids, np.int64)
            if packed is None:
                packed = self._pack(list(zip(add_ids, add_vec, add_cols)))
            vec, cols, codes = packed
            for part, idx in self._groups(cols, vec):
                total = n if idx is None else len(idx)
                at = 0
                while at < total:
                    seg, si = self._room(total - at, part)
                    take = min(total - at, seg.cap - seg.used)
                    sel = slice(at, at + take) if idx is None else idx[at:at + take]
                    a, b = seg.used, seg.used + take
                    seg.ids[a:b] = ids[sel]
                    seg.cols[0, a:b] = 1
                    seg.cols[1:, a:b] = cols[sel].T
                    seg.vec[a:b] = vec[sel]
                    seg.codes[:, a:b] = codes[:, sel]
                    if seg.bits is not None:
                        seg.bits[:, a:b] = K.pack_bits(codes[:, sel])
                    seg.used = b
                    seg.widen(seg.cols[1:, a:b])
                    self.where.update(zip(ids[sel].tolist(), ((si, p) for p in range(a, b))))
                    fresh.append((si, a, take))
                    at += take
        self.db.sync_gpu(self, fresh, dead_by_seg)

    def apply_changes(self, rows, scale=None, labels=None):
        """Bản sao: ghi bền các thay đổi của máy chủ rồi áp vào chỉ mục. rows: (id, seq, deleted, vec, cols, văn bản).
        scale: thang của máy chủ (bản sao phải dùng đúng thang đó để điểm 8 bit giống hệt). labels: {số: nhãn} của
        máy chủ cho các hàng này (labels_of)."""
        self._heal()
        with self.wlock:
            self._check_open()
            if scale is not None and self.scale != scale:
                if self.scale is not None:
                    raise BadRequest(f"thang của máy chủ ({scale}) khác thang bản sao ({self.scale})")
                self._set_scale(scale)
            pairs = [(int(i), str(name)) for i, name in (labels or {}).items()]
            return self._apply_replica([r for r in rows if r[1] > self.store.seq], pairs)

    def _apply_replica(self, rows, labels):
        if not rows:
            return 0
        if self.scale is None:
            raise BadRequest("bản sao chưa biết thang của máy chủ")
        clean = []
        for rid, seq, deleted, vec, cols, txt in rows:
            if deleted:
                clean.append((rid, seq, True, None, None, None))
            else:
                clean.append((rid, seq, False, np.asarray(vec, np.float32), np.asarray(cols, np.int32), txt))
        self.store.apply(clean, labels)
        self._learn_labels(labels)
        with self.lock:
            self._apply([r[:5] for r in clean])
        return len(clean)

    # ---------- tìm ----------
    def search(self, q, k=10, flt=None, refine=True, coarse=None, probe=None, graph=None, **options):
        """coarse, probe, graph: tìm gần đúng (mặc định tắt), xem đầu tệp. options: min_score, group_by, diversity,
        exclude_ids, program, args (xem _options)."""
        v = self._clean_vectors(q)
        if len(v) != 1:
            raise BadRequest("search nhận đúng một vector; nhiều câu thì dùng search_many")
        return self._ask(v, k, flt, refine, coarse, probe, graph, **options)[0]

    def search_many(self, qs, k=10, flt=None, refine=True, coarse=None, probe=None, graph=None, **options):
        """Nhiều câu cùng k, bộ lọc và tuỳ chọn; được gộp như khi nhiều người hỏi cùng lúc. Trả danh sách kết quả."""
        if not len(qs):
            self._check_approx(coarse, probe, graph)
            return []
        return self._ask(self._clean_vectors(qs), k, flt, refine, coarse, probe, graph, **options)

    @staticmethod
    def _clean_score(name, x):
        if x is None:
            return None
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)) \
                or not math.isfinite(x):
            raise BadRequest(f"{name} phải là số hữu hạn")
        return float(x)

    def _exclude(self, ids):
        if ids is None:
            return None
        if not isinstance(ids, (list, tuple, set, frozenset, np.ndarray)) or len(ids) > MAX_EXCLUDE:
            raise BadRequest(f"exclude_ids phải là danh sách tối đa {MAX_EXCLUDE} id")
        return frozenset(clean_ids(ids)) or None

    def _options(self, coarse, min_score=None, group_by=None, diversity=None, exclude_ids=None, program=None,
                 args=None):
        """Kiểm các tuỳ chọn của một lần hỏi: trả (tham số cho Query, (Program, giá trị tham số) | None).
        min_score: chỉ trả hàng có score >= ngưỡng. group_by: tên cột số hoặc chữ, mỗi giá trị chỉ lấy hàng tốt
        nhất. diversity: 0..1, càng lớn kết quả càng khác nhau (thứ tự trả về là thứ tự chọn). exclude_ids: các id bỏ
        qua. program, args: chương trình điểm đã đăng ký; score là điểm của nó, similarity là độ giống."""
        out = dict(min_score=self._clean_score("min_score", min_score), exclude=self._exclude(exclude_ids))
        if group_by is not None:
            if not isinstance(group_by, str):
                raise BadRequest("group_by phải là tên một cột")
            col = self.schema.column(group_by)
            if col.type == "tags":
                raise BadRequest("group_by phải là tên một cột số hoặc cột chữ")
            out["group"] = (col.row, col.type == "text")
        diversity = self._clean_score("diversity", diversity)
        if diversity is not None:
            if not 0 <= diversity <= 1:
                raise BadRequest("diversity phải trong khoảng từ 0 đến 1")
            out["diversity"] = diversity or None
        if program is None:
            if args is not None:
                raise BadRequest("args chỉ dùng cùng program")
            return out, None
        if coarse is not None:
            raise BadRequest("program không dùng cùng coarse")
        # không lấy self.lock: chờ khoá ở đây thì câu này lỡ lượt gộp đang tới. Đọc meta/compiled là nguyên tử, bản
        # dịch luôn được so lại với mã đang đăng ký; bộ đã đóng thì _answer báo.
        compiled = self._program(program)
        return out, (compiled, compiled.bind(args, self._label_id))

    def keyword_search(self, query, k=10, flt=None, mode="any", exclude_ids=None):
        """Tìm trong văn bản đi kèm các vector. mode "any": khớp một từ khoá là đủ; "all": phải khớp mọi từ. Kết quả
        xếp theo BM25 (score lớn = khớp hơn), cùng điểm thì id nhỏ trước; bộ lọc cột áp dụng như khi tìm vector."""
        try:
            terms, mode = split_terms(query), check_mode(mode)
        except KeywordError as e:
            raise BadRequest(str(e)) from None
        if not is_int(k):
            raise BadRequest("k phải là số nguyên")
        exclude = self._exclude(exclude_ids) or frozenset()
        bounds, residual = self._split(self._tree(flt))
        if bounds is None or k <= 0:
            return []
        if not self.store.has_fts:
            raise Unavailable("bản SQLite trên máy này không có FTS5, không tìm từ khoá được")
        k = min(int(k), MAX_K)
        self._heal()
        limit = max(4 * k, 64)
        while True:
            with self._reading():
                found = self.store.keyword_ids(terms, mode, limit)
            hits = self._visible([f for f in found if f[0] not in exclude], bounds, residual, k)
            # đủ k hàng thoả bộ lọc, hoặc kho đã hết văn bản khớp: không cần lấy thêm
            if len(hits) >= k or len(found) < limit:
                return hits
            limit *= 4

    def _visible(self, found, bounds, residual, k):
        """Giữ các (id, điểm) còn sống trong chỉ mục và thoả bộ lọc, theo thứ tự cũ, tối đa k."""
        out = []
        with self.lock:
            self._check_open()
            for rid, score in found:
                at = self.where.get(rid)
                if at is None:
                    continue
                cols = self.segments[at[0]].cols[:, at[1]]
                if ((cols >= bounds[:, 0]) & (cols <= bounds[:, 1])).all() and (
                        residual is None or S.mask(residual, cols[:, None])[0]):
                    out.append(self._hit(rid, score, cols[1:]))
                    if len(out) == k:
                        break
        return out

    def _hit(self, rid, score, row):
        hit = dict(id=int(rid), score=float(score), columns=self.schema.decode(row, self.label_names.get))
        expires = self.schema.expires_at(row)
        if expires is not None:
            hit["expires_at"] = expires
        return hit

    def hybrid_search(self, q, query, k=10, flt=None, mode="any", refine=True, vector_weight=1.0,
                      keyword_weight=1.0, coarse=None, probe=None, exclude_ids=None):
        """Tìm lai: một vector q và từ khoá `query`, trộn hai bảng xếp hạng bằng RRF (xem keyword.py). Mỗi kết quả có
        score (điểm RRF), vector_score và keyword_score (None nếu hàng chỉ có ở bảng kia). Hai lần tìm chạy lần lượt
        nên nếu có người ghi đúng lúc đó, hai bảng có thể thuộc hai thời điểm sát nhau."""
        try:
            vw, kw = check_weight("vector_weight", vector_weight), check_weight("keyword_weight", keyword_weight)
        except KeywordError as e:
            raise BadRequest(str(e)) from None
        v = self._clean_vectors(q)
        if len(v) != 1:
            raise BadRequest("tìm lai nhận đúng một vector")
        if not is_int(k):
            raise BadRequest("k phải là số nguyên")
        if k <= 0:
            return []
        k = min(int(k), MAX_K)
        depth = min(MAX_K, max(4 * k, HYBRID_DEPTH))
        by_keyword = self.keyword_search(query, depth, flt, mode, exclude_ids)    # kiểm đầu vào từ khoá trước khi quét
        by_vector = self._ask(v, depth, flt, refine, coarse, probe, exclude_ids=exclude_ids)[0]
        try:
            return fuse(by_vector, by_keyword, k, vw, kw)
        except KeywordError as e:
            raise BadRequest(str(e)) from None

    def _check_approx(self, coarse, probe, graph=None):
        for name, value in (("coarse", coarse), ("probe", probe), ("graph", graph)):
            if value is not None and (not is_int(value) or value < 1):
                raise BadRequest(f"{name} phải là số nguyên dương")
        if probe is not None and self.clusters is None:
            raise BadRequest(f"bộ sưu tập {self.name} chưa gom cụm nên không dùng được probe")
        if graph is not None and (coarse is not None or probe is not None):
            raise BadRequest("graph không dùng cùng coarse hay probe")

    def _ask(self, vectors, k, flt, refine, coarse=None, probe=None, graph=None, **options):
        self._check_approx(coarse, probe, graph)
        if not is_int(k):
            raise BadRequest("k phải là số nguyên")
        extra, program = self._options(coarse, **options)
        bounds, residual = self._split(self._tree(flt))
        if bounds is None or k <= 0 or self.scale is None:          # chưa ghi lô nào: không có gì để tìm
            return [[] for _ in vectors]
        k = min(int(k), MAX_K)
        coarse = None if coarse is None else min(int(coarse), COARSE_MAX)
        self._heal()
        if program is not None:
            extra["rank"] = P.Rank(program[0], program[1], self.scale)

        # đồ thị chỉ phục vụ câu không có bộ lọc / xếp hạng riêng / gộp nhóm; câu khác đi đường chính xác
        size = None
        if (graph is not None and flt is None and program is None and not self.schema.ttl and k <= G.MAX_SIZE
                and "group" not in extra and extra.get("diversity") is None):
            size = min(G.MAX_SIZE, max(G.MIN_SIZE, k, int(graph)))

        def run(todo):
            asks = [Query(v, K.query_code(v, self.scale, self.words), bounds, k, refine, coarse, probe,
                          residual=residual, **extra) for v in todo]
            for ask in asks:
                ask.graph = size
            return self._run(asks)

        keys = self._cache_keys(vectors, k, flt, refine, coarse, probe, dict(options, graph=size))
        if keys is None:
            return run(vectors)
        version = self.version              # đọc trước khi tính: ghi chen vào thì kết quả này không được cất
        found = [self.cache.get(key, version) for key in keys]
        missing = [i for i, f in enumerate(found) if f is None]
        if missing:
            for i, result in zip(missing, run([vectors[i] for i in missing])):
                found[i] = result
                self.cache.put(keys[i], version, self.version, result)
        return found

    def _cache_keys(self, vectors, k, flt, refine, coarse, probe, options):
        """Khoá đệm của từng câu, hoặc None khi không đệm được: tắt đệm, bộ có ttl (kết quả đổi theo giờ), hay tuỳ
        chọn không đổi ra chuỗi ổn định được. Khoá gồm mọi thứ làm đổi kết quả (vector, k, bộ lọc, tuỳ chọn)."""
        if not self.cache.entries or self.schema.ttl:
            return None
        try:
            rest = json.dumps([k, flt, refine, coarse, probe, options], sort_keys=True, default=_option_key)
        except (TypeError, ValueError):
            return None
        return [(v.tobytes(), rest) for v in vectors]

    def _run(self, jobs):
        """Xếp các câu vào bộ gộp và chờ; trả danh sách kết quả."""
        step = self.db.max_batch
        for lo in range(0, len(jobs), step):         # từng lượt một: không giữ ứng viên thô của mọi câu cùng lúc
            part = jobs[lo:lo + step]
            self.combiner.submit(part)
            for ask in part:
                if ask.pending is not None:          # ngoài khoá chung: lượt quét sau chạy gối lên phần này
                    self._finish(ask, *ask.pending)
                    ask.pending = None
                    if ask.error is not None:
                        raise ask.error
        return [j.out for j in jobs]

    def _after(self, ask):
        """Chốt kết quả của câu đã có đủ điểm float32 từ card (chạy ngoài khoá chung, do người dẫn làm cho cả lượt)."""
        if ask.pending is not None:
            part, cols = ask.pending
            ask.pending = None
            self._finish(ask, part, cols)

    def _answer(self, batch):
        """Trả lời một lượt câu hỏi (gọi dưới self.lock). Câu chính xác và câu qua chỉ mục 1 bit quét riêng."""
        self._check_open()
        if self.db.gpu is not None:
            self.answers += 1
            if self.answers % REBALANCE_EVERY == 0:
                self.swaps += self.db.rebalance(self)
        for ask in batch:                            # chọn cụm ở đây: cùng khoá với việc đặt hàng vào đoạn
            if ask.probe is not None and self.clusters is not None:
                ask.probed = frozenset(self.clusters[2][list(clusters.nearest(ask.q64, self.clusters[1], ask.probe))].tolist())
        for ask in batch:                            # hàng phải bỏ: tính ở đây, cùng khoá với lượt quét
            spots = {}
            for rid in ask.exclude or ():
                at = self.where.get(rid)
                if at is not None:
                    spots.setdefault(at[0], []).append(at[1])
            ask.skip = {id(self.segments[si]): np.sort(np.array(at, np.int32)) for si, at in spots.items()}
        near = [a for a in batch if a.graph is not None]
        if near:
            batch = [a for a in batch if a.graph is None] + self._answer_graph(near)
        for group in ([a for a in batch if a.bits is None], [a for a in batch if a.bits is not None]):
            if not group:
                continue
            try:
                self._answer_group(group)
            except Fault:
                if not any(a.rank for a in group):
                    raise
                for ask in group:                    # một chương trình chạy lỗi: chạy lại từng câu để câu khác vẫn xong
                    ask.reset()
                    try:
                        self._answer_group([ask])
                    except Fault as e:
                        if ask.rank is None:
                            raise
                        ask.error = _program_fault(e)

    def _answer_group(self, batch):
        coarse = batch[0].bits is not None
        live = self._to_scan(batch, heat=not coarse)
        if coarse:
            for _, seg in live:
                seg.ensure_bits()
                self.db.place_bits(self, seg)
        # cột của từng đoạn lúc quét: ô của hàng đã ghi không bị sửa (trừ cờ còn sống), nới hay gộp đoạn thì tạo
        # mảng mới, nên giữ tham chiếu là đọc đúng dữ liệu lúc quét kể cả khi đã nhả khoá
        cols = [s.cols for s in self.segments]
        if self.db.gpu is not None:
            parts = self._card_candidates(batch, live)
            if parts is not None:
                for ask, part in zip(batch, parts):
                    # card đã chấm float32: không còn phải đọc đoạn (trừ diversity, phải so các vector với nhau)
                    if ask.diversity is None and all(p[4] is not None for p in part):
                        ask.pending = (part, cols)
                    else:
                        self._finish(ask, part, cols)
                return
        memo = {}                                    # điểm đã chấm của từng đoạn: lần nới c không chấm lại
        todo = list(range(len(batch)))
        while todo:
            found = self._candidates(batch, todo, memo, live)
            todo = [i for i, f in zip(todo, found) if not self._settle(batch[i], cols, *f)]

    def _finish(self, ask, part, cols):
        """Gộp ứng viên các đoạn của một câu rồi chốt kết quả. Ứng viên đủ cho mọi lần nới c nên không gọi card nữa.
        Chỉ được gọi ngoài self.lock khi mọi phần đã có điểm float32 (không phải đọc vector của đoạn). Không xếp cả
        c_max hàng: xếp 2c (đủ cho một lần nới, thường gặp), nới quá thì gộp lại. (điểm, id) là thứ tự toàn phần
        nên mỗi lần đều là đúng tiền tố của bảng đầy đủ."""
        limit = 0
        while True:
            if ask.c > limit:
                limit = min(2 * ask.c, ask.c_max)
                found = self._merge(part, limit)
            if self._settle(ask, cols, *found):
                return

    def _card_candidates(self, batch, live):
        """Với mỗi câu: phần ứng viên của từng đoạn (chưa gộp), đủ cho c tối đa, kèm điểm float32 nếu card đã chấm
        lại. None: đi đường dự phòng."""
        if not live:
            return [[] for _ in batch]
        found = self.db.card_candidates([s for _, s in live], batch)
        if found is None:
            return None
        parts = [[] for _ in batch]
        for (si, seg), per_query in zip(live, found):
            for part, ask, (pos, val, exact) in zip(parts, batch, per_query):
                if covers(ask, seg):
                    part.append((pos, val, seg.ids[pos], np.full(len(pos), si, np.int32), exact))
        return parts

    @staticmethod
    def _merge(part, limit=None):
        """Gộp ứng viên (pos, điểm 8 bit, id, đoạn[, điểm float32]) của các đoạn, xếp (điểm 8 bit giảm, id tăng).
        limit: chỉ trả đúng `limit` hàng đầu của thứ tự đó (id khác nhau nên thứ tự là toàn phần)."""
        if not part:
            return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.int32)
        if len(part) == 1:                           # một đoạn: không cần nối (tránh chép mảng)
            pos, val, ids, segs, *exact = part[0]
        else:
            pos, val, ids, segs, *exact = (None if a[0] is None else np.concatenate(a) for a in zip(*part))
        n = len(val)
        limit = n if limit is None else min(limit, n)
        # một khoá int64 (−điểm, id) thay lexsort hai khoá: điểm là int32, id không âm dưới 2^31 thì vừa 63 bit
        if n and int(ids.min()) >= 0 and int(ids.max()) < 1 << 31:
            key = (~val.astype(np.int64) << 32) | ids.astype(np.int64)      # ~v = -v-1: giảm theo điểm, không tràn
            if limit < n:
                order = np.argpartition(key, limit - 1)[:limit]
                order = order[np.argsort(key[order])]
            else:
                order = np.argsort(key)
        else:
            order = np.lexsort((ids, -val.astype(np.int64)))[:limit]
        return (pos[order], ids[order], segs[order], *(e[order] for e in exact if e is not None))

    def _settle(self, ask, cols, pos, ids, segs, exact=None):
        """Chấm lại float32 (exact: điểm card đã chấm sẵn) và chốt kết quả; False nếu phải nới c. cols: cột của từng
        đoạn lúc quét."""
        m = min(ask.c, len(ids))
        if not m:
            return True
        # thứ tự (điểm 8 bit, id) là thứ tự toàn phần nên c hàng đầu lần trước là tiền tố của lần này:
        # chỉ chấm lại float32 phần mới
        done = len(ask.score)
        new = self._rerank(segs[done:m], pos[done:m], ask.q64) if exact is None else exact[done:m]
        ask.score = score = np.concatenate((ask.score, new))
        value = score
        if ask.rank is not None:
            if m > done:
                part = np.empty((self.ncols + 1, m - done), np.int32)
                for s in np.unique(segs[done:m]):
                    at = np.flatnonzero(segs[done:m] == s)
                    part[:, at] = cols[s][:, pos[done:m][at]]
                try:
                    values = ask.rank.values(new, part)
                except Fault as e:
                    ask.error = _program_fault(e)
                    return True
                ask.value = np.concatenate((ask.value, values.astype(np.float64)))
            value = ask.value
        order = np.lexsort((ids[:m], -value))
        if ask.rank is not None:
            order = order[np.isfinite(value[order])]               # SKIP/NaN/vô cực bị loại (JSON không có Infinity)
        if ask.group is not None and len(order):
            row, text = ask.group
            keys = np.array([cols[s][row + 1, p] for s, p in zip(segs[order], pos[order])], np.int64)
            if text:                                               # không có nhãn thì không gộp với ai
                none = np.flatnonzero(keys == 0)
                keys[none] = -1 - none
            _, first = np.unique(keys, return_index=True)
            order = order[np.sort(first)]
        top = order[:ask.k]
        short = len(top) < ask.k and (ask.group is not None or ask.rank is not None)
        if ask.refine and m >= ask.c and ask.c < ask.c_max and (short or (len(top) and int(top.max()) >= EDGE * m)):
            ask.c = min(2 * ask.c, ask.c_max)
            return False
        if ask.min_score is not None:
            order = order[value[order] >= ask.min_score]
            top = order[:ask.k]
        if ask.diversity is not None and len(order) > 1:
            pool = order[:max(TARGET, 4 * ask.k)]
            vectors = np.stack([self.segments[s].vec[p] for s, p in zip(segs[pool], pos[pool])])
            top = pool[diverse(vectors, value[pool], ask.k, ask.diversity)]
        for t in top:
            hit = self._hit(ids[t], value[t], cols[segs[t]][1:, pos[t]])
            if ask.rank is not None:
                hit["similarity"] = float(score[t])
            ask.out.append(hit)
        return True

    def _candidates(self, batch, todo, memo, live):
        """Với mỗi câu trong todo: gộp ứng viên các đoạn, xếp (điểm 8 bit giảm, id tăng). Chứa chắc chắn c hàng
        tốt nhất toàn bộ."""
        parts = [[] for _ in todo]
        for si, seg in live:
            for part, i, (pos, val) in zip(parts, todo, self.db.segment_candidates(seg, batch, todo, memo)):
                if covers(batch[i], seg):
                    part.append((pos, val, seg.ids[pos], np.full(len(pos), si, np.int32)))
        return [self._merge(part, batch[i].c_max) for part, i in zip(parts, todo)]

    def _to_scan(self, batch, heat=True):
        """[(chỉ số, đoạn)] cần quét cho lượt câu hỏi này: bỏ đoạn rỗng và đoạn mà MỌI câu đều không xét (bộ lọc nằm
        ngoài biên nên chắc chắn không có hàng thoả, hoặc cụm không được chọn). heat: cộng "độ nóng" của đoạn được
        quét (chỉ tính câu dùng chỉ mục 8 bit, vì độ nóng quyết định đoạn 8 bit nào ở trên card)."""
        out = []
        for si, seg in enumerate(self.segments):
            if not seg.used:
                continue
            if any(covers(a, seg) and seg.may_match(a.bounds) for a in batch):
                out.append((si, seg))
            else:
                self.skipped += 1
        if heat:
            for seg in self.segments:
                seg.heat *= 0.99
            for _, seg in out:
                seg.heat += len(batch)
        return out

    def _rerank(self, segs, pos, q64):
        score = np.empty(len(pos), np.float64)
        picks = []
        for s in np.unique(segs):
            at = np.flatnonzero(segs == s)
            order = np.argsort(pos[at])
            picks.append((s, at[order], pos[at][order]))
        if PREFETCH_ROWS:
            prefetch_rows([(self.segments[s].path, self.dim, rows) for s, _, rows in picks])
        for s, at, rows in picks:
            score[at] = exact_dot(self.segments[s].vec[rows], q64)
        return score

    # ---------- ảnh chụp và khôi phục ----------
    def snapshot(self):
        """Ghi ảnh chụp chỉ mục ở seq hiện tại: tệp tạm + fsync + đổi tên. Vector được flush trước."""
        self._heal()
        with self.maint:
            self._check_open()
            return self._write_snapshot()

    def _write_snapshot(self):
        """Gọi khi giữ maint (không đoạn nào bị đóng hay thay). Khoá chỉ mục chỉ giữ để chốt trạng thái: các hàng dưới
        `used` không bao giờ bị ghi lại, riêng cols (cờ còn sống) bị xoá/ghi đè sửa tại chỗ nên chép ra; nới đoạn cấp
        mảng mới nên tham chiếu cũ còn đúng. Ghi tệp, CRC và fsync chạy ngoài khoá, câu tìm không phải chờ đĩa."""
        with self.lock:
            segs = [(s, s.used, s.ids, s.cols[:, :s.used].copy(), s.codes) for s in self.segments]
            seq = self.applied_seq
            header = json.dumps(dict(seq=seq, gen=self.gen, dim=self.dim, words=self.words,
                                     ncols=self.ncols, scale=self.scale, seg_rows=self.seg_rows,
                                     dead=self.dead, used=[t[1] for t in segs], caps=[s.cap for s in self.segments],
                                     clusters=None if self.clusters is None else self.clusters[0],
                                     parts=[s.part for s in self.segments])).encode()
        tmp = self.dir / "snapshot.tmp"
        with open(tmp, "wb") as f:
            crc = _crc_write(f, MAGIC + struct.pack("<I", len(header)) + header, 0)
            for _, u, ids, cols, codes in segs:
                # từng dòng liền nhau: cùng byte như ghi cả mảng theo thứ tự C, không chép hàng trăm MB một lượt
                for row in (ids[:u], *cols, *codes[:, :u]) if u else ():
                    crc = _crc_write(f, memoryview(row).cast("B"), crc)
            f.write(struct.pack("<I", crc))
            f.flush()
            os.fsync(f.fileno())
        for t in segs:
            t[0].flush()
            _fsync(t[0].path)
        replace_file(tmp, self.dir / "snapshot.bin")
        _fsync_dir(self.dir)
        self.snap_seq = seq
        return dict(seq=seq, bytes=(self.dir / "snapshot.bin").stat().st_size)

    def _load_snapshot(self):
        with open(self.dir / "snapshot.bin", "rb") as f:
            size = os.fstat(f.fileno()).st_size
            if size < len(MAGIC) + 8:
                raise ValueError("sai dấu nhận dạng")
            data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)     # không chép cả tệp vào RAM trước
        try:
            self._load_snapshot_from(data)
        finally:
            try:
                data.close()
            except BufferError:        # còn vùng nhìn sót lại (lỗi giữa chừng): để thu rác đóng, giữ nguyên lỗi gốc
                pass

    def _load_snapshot_from(self, data):
        if data[:len(MAGIC)] != MAGIC:
            raise ValueError("sai dấu nhận dạng")
        with memoryview(data) as view:
            if crc32_of(view[:-4]) != struct.unpack("<I", data[-4:])[0]:
                raise ValueError("CRC32 không khớp")
        n = struct.unpack("<I", data[len(MAGIC):len(MAGIC) + 4])[0]
        at = len(MAGIC) + 4
        h = json.loads(data[at:at + n])
        at += n
        if (h["dim"], h["words"], h["ncols"], h["scale"], h["seg_rows"]) != (
                self.dim, self.words, self.ncols, self.scale, self.seg_rows):
            raise ValueError("ảnh chụp không khớp cấu hình bộ sưu tập")
        cluster_id = None if self.clusters is None else self.clusters[0]
        if h.get("clusters") != cluster_id:
            raise ValueError("ảnh chụp chia cụm khác với kho")
        parts = None if cluster_id is None else h["parts"]
        if parts is not None and (len(parts) != len(h["used"]) or any(
                p is not None and not (is_int(p) and 0 <= p < len(self.clusters[1])) for p in parts)):
            raise ValueError("cụm của các đoạn trong ảnh chụp sai")
        if h["seq"] > self.store.seq:
            raise ValueError("ảnh chụp mới hơn SQLite")
        self.gen = h["gen"]
        ncols = self.ncols
        if len(h["caps"]) != len(h["used"]) or any(not 0 <= u <= c <= self.seg_rows
                                                     for u, c in zip(h["used"], h["caps"])):
            raise ValueError("kích thước đoạn trong ảnh chụp sai")
        for i, (u, cap) in enumerate(zip(h["used"], h["caps"])):
            seg = Segment(self.dir / f"vec_g{self.gen}_s{i}.f32", cap, self.dim, self.words, ncols, False)
            for arr in (seg.ids, seg.cols, seg.codes):
                width = arr.shape[0] if arr.ndim == 2 else 1
                size = width * u * arr.itemsize
                block = np.frombuffer(data, arr.dtype, width * u, at)
                if arr.ndim == 2:
                    arr[:, :u] = block.reshape(width, u)
                else:
                    arr[:u] = block
                del block                         # giải phóng vùng nhìn để đóng được ánh xạ tệp
                at += size
            seg.used = u
            seg.refresh_zone()
            if parts is None:
                self._derive_part(seg)
            else:
                seg.part = parts[i]
            self.segments.append(seg)
        if at != len(data) - 4:
            raise ValueError("độ dài ảnh chụp sai")
        self._reindex_open()
        for si, seg in enumerate(self.segments):
            live = np.flatnonzero(seg.cols[0, :seg.used])
            self.where.update(zip(seg.ids[live].tolist(), zip(itertools.repeat(si), live.tolist())))
        self.dead = h["dead"]
        self.applied_seq = self.snap_seq = h["seq"]

    def _drop_index(self):
        if getattr(self, "graph", None) is not None:      # mở bộ hỏng gọi tới đây khi chưa có thuộc tính
            self._drop_graph()
        for seg in self.segments:
            self.db.unplace(seg)
            seg.close()
        self.segments, self.where, self.dead, self.applied_seq, self.snap_seq = [], {}, 0, 0, 0
        self.open = {}

    def _open_index(self):
        """Ảnh chụp (nếu đọc được và khớp) + phát lại SQLite từ seq của ảnh chụp; không thì dựng lại từ đầu."""
        with self.lock:
            how = "rebuild"
            reason = None
            if (self.dir / "snapshot.bin").exists() and self.scale is not None:
                try:
                    self._load_snapshot()
                    how = "snapshot"
                except (ValueError, KeyError, OSError) as e:
                    reason = f"ảnh chụp bị từ chối: {e}"
                    K.log(self.name, reason, "-> dựng lại từ SQLite")
                    self._drop_index()
            if how == "rebuild":
                # bỏ ảnh chụp cũ trước khi ghi đè tệp vector (tránh lần mở sau ghép ảnh chụp cũ với tệp mới)
                (self.dir / "snapshot.bin").unlink(missing_ok=True)
                self._remove_stale_files()        # trả chỗ đĩa trước khi ghi lại
                self.gen += 1
            for seg in self.segments:
                self.db.place(seg)
            replayed = self._replay(self.applied_seq)
            self._remove_stale_files()
            self.recovery = dict(method=how, replayed=replayed, reason=reason)
            if (self.dir / "graph.bin").exists():
                self.recovery["graph"] = self._load_graph()

    def _replay(self, since):
        conn = self.store.read_conn()
        n = 0
        try:
            while True:
                rows = self.store.changes(since, 20000, conn)
                if not rows:
                    return n
                batch = []
                for rid, seq, deleted, vec, cols, _ in rows:
                    batch.append((rid, seq, bool(deleted), None if deleted else np.frombuffer(vec, "<f4"),
                                  None if deleted else np.frombuffer(cols, "<i4")))
                self._apply(batch)
                since = rows[-1][1]
                n += len(rows)
        finally:
            conn.close()

    def _remove_stale_files(self):
        with self.lock:                          # không để lô ghi tạo đoạn mới giữa lúc liệt kê và xoá
            keep = {s.path.name for s in self.segments}
            for p in self.dir.glob("vec_g*_s*.f32"):
                if p.name not in keep:
                    try:
                        p.unlink()
                    except PermissionError:      # còn ánh xạ ở tiến trình khác (Windows): để lần mở sau dọn
                        K.log(self.name, "chưa xoá được tệp cũ", p.name)

    # ---------- gom cụm ----------
    def build_clusters(self, n=None, groups=None):
        """Gom các hàng theo độ giống nhau thành n cụm (mặc định theo số hàng) để tìm có `probe` chỉ quét vài cụm; n = 0
        bỏ gom cụm. Tâm cụm tìm trên một mẫu, lưu trong kho, rồi các đoạn được xếp lại như một lượt dọn (ghi và tìm
        vẫn chạy). Hàng ghi sau đó vào cụm có tâm gần nhất. Tìm không kèm probe cho kết quả y như chưa gom.
        groups: gộp các cụm gần nhau thành ít đoạn hơn (mặc định mỗi cụm một đoạn) để tìm chính xác trên card không
        phải gọi card quá nhiều lần; đổi lại probe quét cả đoạn."""
        if n is not None and (not is_int(n) or not 0 <= n <= clusters.MAX_CLUSTERS):
            raise BadRequest(f"số cụm phải là số nguyên từ 0 đến {clusters.MAX_CLUSTERS}")
        if groups is not None and (not is_int(groups) or not 1 <= groups <= clusters.MAX_CLUSTERS):
            raise BadRequest(f"số đoạn phải là số nguyên từ 1 đến {clusters.MAX_CLUSTERS}")
        if self.part_col is not None:
            raise BadRequest(f"bộ sưu tập {self.name} đã chia nhóm theo cột nên không gom cụm được")
        self._heal()
        with self.maint:
            record = None
            with self.lock:
                self._check_open()
                rows = len(self.where)
                if n == 0 and self.clusters is None:
                    return dict(clusters=0, rows=rows)
                if n != 0:
                    if not rows:
                        raise BadRequest("chưa có hàng nào để gom cụm")
                    n = clusters.default_count(rows) if n is None else int(n)
                    take = min(rows, max(clusters.SAMPLE_MIN, clusters.SAMPLE_PER_CLUSTER * n))
                    ids = np.sort(np.fromiter(self.where, np.int64, rows))       # mẫu không phụ thuộc cách đặt đoạn
                    ids = ids[np.sort(np.random.default_rng(clusters.SEED).choice(rows, take, replace=False))]
                    sample = np.stack([self.segments[s].vec[p] for s, p in map(self.where.__getitem__, ids.tolist())])
            if n != 0:
                n = min(n, len(sample))
                centroids = clusters.kmeans(sample, n)                      # ngoài khoá: ghi và tìm không phải chờ
                record, n = clusters.encode(centroids, groups), len(centroids)
            with self.wlock, self.lock:
                self._check_open()
                with self._mutating():
                    self.set_meta(clusters=record)
                    self.clusters = clusters.decode(record, self.dim)
                    for seg in self.segments:           # số hiệu cũ không còn nghĩa: luôn quét tới khi xếp lại xong
                        seg.part = None
                    self.open = {}
            self._compact()
            return dict(clusters=n, rows=len(self.where))

    # ---------- dọn hàng chết ----------
    def compact(self):
        """Gom hàng sống sang thế hệ đoạn mới. Ghi và tìm vẫn chạy; chỉ khoá ngắn lúc chốt."""
        self._heal()
        with self.maint:
            self._check_open()
            return self._compact()

    def _compact(self):
        with self.lock:
            self._check_open()
            self.compacting = set()
            for seg in self.segments:      # ghi trong lúc dựng sang đoạn mới: không nới/ánh xạ lại đoạn đang được đọc
                seg.sealed = True
            plan = [(si, np.flatnonzero(s.cols[0, :s.used])) for si, s in enumerate(self.segments)]
            gen = self.gen + 1
            dead_before = self.dead
        new, swapped = [], False
        try:
            where = self._build_generation(plan, gen, new)
            with self.lock:
                self._check_open()                     # lô ghi hỏng trong lúc dựng: bỏ lượt dọn này
                swapped = True
                with self._mutating():
                    touched, old = self._swap_generation(new, where, gen)
            for seg in old:                            # ngoài khoá; tệp của chúng bị xoá ngay sau ảnh chụp
                seg.discard()
            del old
            self.snapshot()
            self._remove_stale_files()
            return dict(dead_before=dead_before, dead_after=self.dead, rows=len(self.where), touched=touched)
        except BaseException:
            if not swapped:                            # trả chỗ đĩa của thế hệ dựng dở
                for seg in new:
                    seg.close()
                self._remove_stale_files()
            raise
        finally:
            self.compacting = None

    def _swap_generation(self, new, where, gen):
        """Thay các đoạn cũ bằng thế hệ mới (gọi dưới self.lock). Trả (số id bị ghi/xoá trong lúc dựng, các đoạn cũ);
        người gọi đóng các đoạn cũ sau khi nhả khoá."""
        touched = self.compacting
        for rid in touched:                            # chỉnh các id bị ghi/xoá trong lúc dựng
            spot = where.pop(rid, None)
            if spot is not None:
                new[spot[0]].cols[0, spot[1]] = 0
        live_now = [(rid, self.where[rid]) for rid in touched if rid in self.where]
        old = self.segments
        for seg in old:
            self.db.unplace(seg)
        self.segments, self.where, self.gen = new, where, gen
        self.version += 1
        self._reindex_open()
        self.dead = sum(int(s.used - s.cols[0, :s.used].sum()) for s in new)
        for seg in new:
            self.db.place(seg)
        moved = []
        for rid, (s, p) in live_now:
            o = old[s]
            moved.append((rid, self.applied_seq, False, np.array(o.vec[p]), o.cols[1:, p].copy()))
        self.compacting = None
        self._apply(moved)
        return len(touched), old

    def _build_generation(self, plan, gen, new):
        """Chép các hàng sống vào các đoạn thế hệ gen (thêm vào `new`); trả về id -> (đoạn, hàng). Có chia nhóm thì
        mỗi nhóm có đoạn riêng (các giá trị nhiều hàng nhất, tối đa MAX_PARTS; phần dư vào nhóm chung None)."""
        ncols = self.ncols
        where = {}
        own = self._own_parts(plan)
        pieces = [(si, part, rows) for si, live in plan for part, rows in self._split_live(si, live, own)]
        left = {}
        for _, part, rows in pieces:
            left[part] = left.get(part, 0) + len(rows)
        cur, cur_index = {}, {}
        for si, part, rows in pieces:
            old = self.segments[si]
            at = 0
            while at < len(rows):
                c = cur.get(part)
                if c is None or c.used == c.cap:
                    c = cur[part] = Segment(self.dir / f"vec_g{gen}_s{len(new)}.f32", self._first_cap(left[part]),
                                            self.dim, self.words, ncols, fresh=True)
                    c.part = part
                    new.append(c)
                    index = len(new) - 1
                    cur_index[part] = index
                take = rows[at:at + c.cap - c.used]
                a, b = c.used, c.used + len(take)
                c.ids[a:b] = old.ids[take]
                c.cols[:, a:b] = old.cols[:, take]
                c.codes[:, a:b] = old.codes[:, take]
                c.vec[a:b] = old.vec[take]
                c.used = b
                c.widen(c.cols[1:, a:b])
                where.update(zip(c.ids[a:b].tolist(), ((cur_index[part], p) for p in range(a, b))))
                at += len(take)
                left[part] -= len(take)
        return where

    def _own_parts(self, plan):
        """Các giá trị chia nhóm được đoạn riêng khi dọn: nhiều hàng sống nhất trước, tối đa MAX_PARTS."""
        if self.part_col is None:
            return set()
        counts = {}
        for si, live in plan:
            vals, n = np.unique(self.segments[si].cols[1 + self.part_col, live], return_counts=True)
            for v, c in zip(vals.tolist(), n.tolist()):
                counts[v] = counts.get(v, 0) + c
        return set(sorted(counts, key=lambda v: (-counts[v], v))[:MAX_PARTS])

    def _split_live(self, si, live, own):
        """Danh sách (nhóm, hàng sống) của một đoạn cũ, giữ thứ tự hàng; nhóm None = đoạn chung hoặc không chia nhóm."""
        if not len(live):
            return []
        if self.clusters is not None:           # đọc vector từng khúc để không nạp cả đoạn vào RAM một lúc
            vec = self.segments[si].vec
            labels = self.clusters[2][np.concatenate([clusters.assign(vec[live[lo:lo + 4096]], self.clusters[1])
                                                      for lo in range(0, len(live), 4096)])]
            return [(v, live[labels == v]) for v in np.unique(labels).tolist()]
        if self.part_col is None:
            return [(None, live)]
        vals = self.segments[si].cols[1 + self.part_col, live]
        inside = np.isin(vals, np.fromiter(own, np.int64, len(own)))
        out = [(v, live[vals == v]) for v in np.unique(vals[inside]).tolist()]
        if not inside.all():
            out.append((None, live[~inside]))
        return out

    @contextmanager
    def _reading(self):
        """Đọc kho ngoài các khoá của bộ sưu tập (không chờ lượt dọn hay ảnh chụp); close() chờ đọc xong."""
        with self.idle:
            if self.closed:
                raise BadRequest(f"bộ sưu tập {self.name} đã đóng hoặc đã xoá")
            self.readers += 1
        try:
            yield
        finally:
            with self.idle:
                self.readers -= 1
                self.idle.notify_all()

    def changes(self, since, limit):
        """Một trang thay đổi sau seq `since`, đọc bằng kết nối riêng."""
        with self._reading():
            conn = self.store.read_conn()
            try:
                return self.store.changes(since, limit, conn)
            finally:
                conn.close()

    def reclaim(self, force=False):
        """Trả lại chỗ đĩa của vector không còn hàng nào dùng (tệp vectors_*.bin). Tự chạy ở luồng nền khi đáng làm;
        force=True thì làm ngay. True nếu đã gom."""
        with self.maint:
            if self.closed:
                return False
            return self.store.reclaim(len(self.where), force)

    def close(self, snapshot=True):
        with self.maint, self.wlock:
            if self.closed:
                return
            if snapshot and not self.stale and self.applied_seq > self.snap_seq:
                self._write_snapshot()
            with self.lock:
                self.closed = True
                self._drop_graph()
                for seg in self.segments:
                    self.db.unplace(seg)
                    seg.close()
                self.segments = []
            with self.idle:
                self.idle.wait_for(lambda: not self.readers)
            self.store.close()


def _program_fault(e):
    return BadRequest(f"chương trình điểm lỗi khi chạy: {e} (mỗi hàng tối đa {P.BUDGET} lần lặp)")


def _fsync(path):
    fd = os.open(path, os.O_RDWR | getattr(os, "O_BINARY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def replace_file(src, dst):
    """os.replace, chờ qua lúc một chương trình khác đang giữ tệp: trên Windows phần mềm quét mở tệp vừa ghi vài
    mili giây (đo được ~3 trên 1000 lần) và lệnh đổi tên bị từ chối. Quá BUSY_WAIT_S thì coi là lỗi thật."""
    deadline = time.monotonic() + BUSY_WAIT_S
    while True:
        try:
            return os.replace(src, dst)
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.005)


def _fsync_dir(path):
    if os.name == "nt":                     # Windows không fsync thư mục; os.replace đã bền theo NTFS journal
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
