"""Một bộ sưu tập vector: kho bền SQLite + chỉ mục 8 bit chia đoạn (trên card, chép tạm lên card, hoặc CPU).

Thư mục của bộ sưu tập:
  data.db              SQLite: meta + rows (nguồn sự thật)
  snapshot.bin         ảnh chụp chỉ mục ở một seq (CRC32; hỏng thì dựng lại từ SQLite)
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
"""
import json
import math
import os
import struct
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import clusters, native
from . import kernels as K
from .batching import Combiner, Job
from .keyword import KeywordError, check_mode, check_weight, fuse, split_terms

MAGIC = b"SYNVECS2"
BUSY_WAIT_S = 2.0
TARGET, C_MAX, EDGE = 50, 800, 0.25
MAX_PARTS = 256                              # số giá trị chia nhóm có đoạn riêng; thêm nữa vào đoạn chung
REBALANCE_EVERY = 8                          # cứ từng này lượt trả lời thì xét đổi chỗ đoạn nóng/nguội trên card
PREFETCH_ROWS, PREFETCH_THREADS = 16, 16     # từng này hàng vector trở lên: đọc song song để ổ SSD có hàng đợi sâu
_prefetcher = None
MAX_K = 1000                                   # k lớn hơn bị cắt về mức này
COARSE_MAX = 100_000                           # số ứng viên tối đa khi tìm qua chỉ mục 1 bit
HYBRID_DEPTH = 50                              # tìm lai: mỗi bảng xếp hạng lấy ít nhất chừng này hàng trước khi trộn


class BadRequest(ValueError):
    """Lỗi do đầu vào của người gọi (trả 400 qua mạng)."""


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

    def __init__(self, vec, code, bounds, k, refine, coarse=None, probe=None):
        self.q64, self.qcode, self.bounds, self.k, self.refine = vec.astype(np.float64), code, bounds, k, refine
        self.probe, self.probed = probe, None       # probed: tập cụm được quét (None: mọi đoạn)
        if coarse is None:
            self.bits = None
            self.c_max = max(C_MAX if refine else TARGET, k)
            self.c = max(TARGET, k)
        else:                                       # chỉ mục 1 bit: lấy đúng một lượt `coarse` hàng, không nới
            self.bits = K.query_bits(code)
            self.c = self.c_max = max(coarse, k)
        self.score = np.empty(0, np.float64)        # điểm float32 của tiền tố ứng viên đã chấm lại
        self.pending = None                         # (phần ứng viên, cột lúc quét): luồng người hỏi tự chốt
        self.out = []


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


def prefetch_rows(wanted):
    """wanted: [(đường dẫn tệp, dim, các hàng)]. Chỉ làm ấm bộ nhớ đệm: không đổi byte nào, nên điểm chấm lại giống hệt."""
    global _prefetcher
    n = sum(len(r) for _, _, r in wanted)
    if n < PREFETCH_ROWS:
        return
    if _prefetcher is None:
        _prefetcher = ThreadPoolExecutor(PREFETCH_THREADS, "synvec-prefetch")
    jobs = []
    for path, dim, rows in wanted:
        step = max(1, -(-len(rows) // PREFETCH_THREADS))
        jobs += [_prefetcher.submit(_read_rows, path, dim, rows[i:i + step]) for i in range(0, len(rows), step)]
    for j in jobs:
        j.result()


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
        self.vec.flush()
        self.vec = None
        with open(self.path, "r+b") as f:
            f.truncate(4 * cap * self.dim)
        self.vec = np.memmap(self.path, np.float32, mode="r+", shape=(cap, self.dim))
        self.cap = cap

    def ensure_bits(self):
        if self.bits is None:
            bits = np.zeros((-(-self.codes.shape[0] // 8), self.cap), np.uint32)
            bits[:, :self.used] = K.pack_bits(self.codes[:, :self.used])
            self.bits = bits

    def close(self):
        if self.vec is not None:                            # None: nới hỏng giữa chừng
            self.vec.flush()
            self.vec = None


def _crc_write(f, data, crc):
    f.write(data)
    return zlib.crc32(data, crc)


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
        self.dim, self.columns = int(self.meta["dim"]), list(self.meta["columns"])
        self.words = -(-self.dim // 4)
        if self.dim > K.MAX_DIM:
            raise BadRequest(f"bộ sưu tập {self.name} có {self.dim} chiều, quá mức {K.MAX_DIM}")
        self.seg_rows = int(self.meta.get("segment_rows", self.db.segment_rows))
        by = self.meta.get("partition_by")
        if by is not None and by not in self.columns:
            raise BadRequest(f"bộ sưu tập {self.name} chia nhóm theo cột {by} không có trong lược đồ")
        self.part_col = None if by is None else self.columns.index(by)
        self.clusters = clusters.decode(self.meta.get("clusters"), self.dim)      # None hoặc (mã, tâm [n, dim])
        self.open = {}                         # giá trị chia nhóm -> chỉ số đoạn đang nhận ghi
        self.answers = self.skipped = self.swaps = 0
        # thứ tự lấy khoá: maint -> wlock -> lock -> khoá card
        self.maint = threading.RLock()         # ảnh chụp, dọn, đóng: chạy lần lượt
        self.wlock = threading.Lock()          # người ghi: giữ thứ tự seq giữa SQLite và chỉ mục
        self.lock = threading.RLock()          # chỉ mục: tìm, áp thay đổi, chốt dọn
        self.closed = False
        self.stale = None                      # lý do chỉ mục đang lệch kho (None: khớp)
        self.idle = threading.Condition()      # chờ hết người đọc kho (changes) trước khi đóng kho
        self.readers = 0
        self.combiner = Combiner(self.lock, self._answer, self.db.max_batch)
        self.where = {}
        self.gen = 0
        self.dead = 0
        self.applied_seq = 0
        self.snap_seq = 0
        self.recovery = {}
        self.compacting = None                 # danh sách id bị đụng trong lúc dọn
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
                        scale=self.scale, rows=used - self.dead, slots=used, dead=self.dead, seq=self.applied_seq,
                        snapshot_seq=self.snap_seq, segments=len(self.segments), segment_rows=self.seg_rows,
                        resident_segments=resident, searches=self.combiner.jobs, scans=self.combiner.batches,
                        replica_of=self.meta.get("replica_of"), recovery=self.recovery, stale=self.stale,
                        partition_by=self.meta.get("partition_by"), skipped_scans=self.skipped, swaps=self.swaps,
                        embedder=self.meta.get("embedder"), resident_bit_segments=bit_resident,
                        clusters=0 if self.clusters is None else len(self.clusters[1]),
                        cpu_scan="numpy" if native.load() is None else "native")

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

    def _clean_columns(self, rows_cols, m):
        out = np.zeros((m, len(self.columns)), np.int32)
        if rows_cols is None:
            return out
        if len(rows_cols) != m:
            raise BadRequest("số bộ cột khác số vector")
        for i, cols in enumerate(rows_cols):
            cols = {} if cols is None else cols
            if not isinstance(cols, dict):
                raise BadRequest("cột của mỗi hàng phải là đối tượng {tên cột: giá trị}")
            unknown = set(cols) - set(self.columns)
            if unknown:
                raise BadRequest(f"cột không có trong lược đồ: {sorted(unknown)}")
            for j, name in enumerate(self.columns):
                v = cols.get(name, 0)
                if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or not K.I32_MIN < v <= K.I32_MAX:
                    raise BadRequest(f"cột {name} phải là số nguyên 32 bit (khác {K.I32_MIN})")
                out[i, j] = v
        return out

    def bounds(self, flt):
        """Bộ lọc {cột: [lo, hi]} -> [ncols+1, 2] (hàng 0: còn sống)."""
        b = np.tile(np.array([K.I32_MIN, K.I32_MAX], np.int64), (len(self.columns) + 1, 1))
        b[0] = (1, 1)
        if flt is not None and not isinstance(flt, dict):
            raise BadRequest("filter phải là đối tượng {tên cột: giá trị hoặc [thấp, cao]}")
        empty = False
        for name, rng in (flt or {}).items():
            if name not in self.columns:
                raise BadRequest(f"không có cột {name}")
            pair = rng if isinstance(rng, (list, tuple)) else (rng, rng)
            if len(pair) != 2 or not all(is_int(x) for x in pair):
                raise BadRequest(f"bộ lọc {name} phải là số nguyên hoặc [thấp, cao]")
            j = self.columns.index(name) + 1
            lo, hi = max(int(pair[0]), K.I32_MIN), min(int(pair[1]), K.I32_MAX)
            if lo > hi:
                empty = True
            else:
                b[j] = (lo, hi)
        return None if empty else b.astype(np.int32)

    # ---------- ghi ----------
    def upsert(self, ids, vecs, cols=None, texts=None):
        """texts: văn bản đi kèm từng vector (chỉ lưu, không lập chỉ mục); ghi đè một id mà không kèm thì bỏ văn bản cũ."""
        if self.read_only:
            raise BadRequest("bản sao chỉ đọc")
        ids = clean_ids(ids)
        if not ids and not len(vecs):                           # lô rỗng: không có gì để chốt thang 8 bit
            return dict(written=0, seq=self.store.seq)
        v = self._clean_vectors(vecs)
        if len(ids) != len(v):
            raise BadRequest("số id khác số vector")
        c = self._clean_columns(cols, len(v))
        texts = clean_texts(texts, len(v))
        last = {rid: i for i, rid in enumerate(ids)}            # id lặp trong một lô: bản cuối thắng
        keep = sorted(last.values())
        self._heal()
        with self.wlock:
            self._check_open()
            if self.scale is None:
                self._set_scale(float(np.quantile(np.abs(v), 0.999)) or 1.0)
            seqs, _ = self.store.write([(ids[i], v[i], c[i], texts[i]) for i in keep], [])
            with self.lock:
                self._apply([(ids[i], seq, False, v[i], c[i]) for i, seq in zip(keep, seqs)])
        return dict(written=len(keep), seq=seqs[-1] if seqs else self.store.seq)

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
        """{id: văn bản} đã ghi kèm vector; id đã xoá hoặc không có văn bản thì không có trong kết quả."""
        ids = clean_ids(ids)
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
            self.db.unplace(seg)
            seg.grow(min(self.seg_rows, max(2 * seg.cap, self._first_cap(seg.used + need))))
            self.db.place(seg)
        elif seg is None or seg.sealed or seg.used == seg.cap:
            seg = Segment(self.dir / f"vec_g{self.gen}_s{len(self.segments)}.f32", self._first_cap(need), self.dim,
                          self.words, len(self.columns), fresh=True)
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

    def _apply(self, changes):
        """Áp thay đổi (id, seq, deleted, vec, cols) vào chỉ mục. Mỗi id xuất hiện nhiều nhất một lần trong một lần
        gọi (lô ghi đã bỏ id lặp; SQLite giữ một hàng cho mỗi id). Gọi dưới self.lock."""
        with self._mutating():
            self._apply_rows(changes)

    def _apply_rows(self, changes):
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
            vec = np.asarray(np.stack(add_vec), np.float32)
            cols = np.asarray(np.stack(add_cols), np.int32).reshape(n, len(self.columns))
            codes = K.pack_rows(vec, self.scale, self.words)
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

    def apply_changes(self, rows, scale=None):
        """Bản sao: ghi bền các thay đổi của máy chủ rồi áp vào chỉ mục. rows: (id, seq, deleted, vec, cols, văn bản).
        scale: thang của máy chủ (bản sao phải dùng đúng thang đó để điểm 8 bit giống hệt)."""
        self._heal()
        with self.wlock:
            self._check_open()
            if scale is not None and self.scale != scale:
                if self.scale is not None:
                    raise BadRequest(f"thang của máy chủ ({scale}) khác thang bản sao ({self.scale})")
                self._set_scale(scale)
            return self._apply_replica([r for r in rows if r[1] > self.store.seq])

    def _apply_replica(self, rows):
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
        self.store.apply(clean)
        with self.lock:
            self._apply([r[:5] for r in clean])
        return len(clean)

    # ---------- tìm ----------
    def search(self, q, k=10, flt=None, refine=True, coarse=None, probe=None):
        """coarse, probe: tìm gần đúng (mặc định tắt), xem đầu tệp."""
        v = self._clean_vectors(q)
        if len(v) != 1:
            raise BadRequest("search nhận đúng một vector; nhiều câu thì dùng search_many")
        return self._ask(v, k, flt, refine, coarse, probe)[0]

    def search_many(self, qs, k=10, flt=None, refine=True, coarse=None, probe=None):
        """Nhiều câu cùng k và bộ lọc; được gộp như khi nhiều người hỏi cùng lúc. Trả về danh sách kết quả."""
        if not len(qs):
            self._check_approx(coarse, probe)
            return []
        return self._ask(self._clean_vectors(qs), k, flt, refine, coarse, probe)

    def keyword_search(self, query, k=10, flt=None, mode="any"):
        """Tìm trong văn bản đi kèm các vector. mode "any": khớp một từ khoá là đủ; "all": phải khớp mọi từ. Kết quả
        xếp theo BM25 (score lớn = khớp hơn), cùng điểm thì id nhỏ trước; bộ lọc cột áp dụng như khi tìm vector."""
        try:
            terms, mode = split_terms(query), check_mode(mode)
        except KeywordError as e:
            raise BadRequest(str(e)) from None
        if not is_int(k):
            raise BadRequest("k phải là số nguyên")
        b = self.bounds(flt)
        if b is None or k <= 0:
            return []
        if not self.store.has_fts:
            raise Unavailable("bản SQLite trên máy này không có FTS5, không tìm từ khoá được")
        k = min(int(k), MAX_K)
        self._heal()
        limit = max(4 * k, 64)
        while True:
            with self._reading():
                found = self.store.keyword_ids(terms, mode, limit)
            hits = self._visible(found, b, k)
            # đủ k hàng thoả bộ lọc, hoặc kho đã hết văn bản khớp: không cần lấy thêm
            if len(hits) >= k or len(found) < limit:
                return hits
            limit *= 4

    def _visible(self, found, bounds, k):
        """Giữ các (id, điểm) còn sống trong chỉ mục và thoả bộ lọc, theo thứ tự cũ, tối đa k."""
        out = []
        with self.lock:
            self._check_open()
            for rid, score in found:
                at = self.where.get(rid)
                if at is None:
                    continue
                cols = self.segments[at[0]].cols[:, at[1]]
                if ((cols >= bounds[:, 0]) & (cols <= bounds[:, 1])).all():
                    out.append(dict(id=int(rid), score=float(score),
                                    columns={n: int(x) for n, x in zip(self.columns, cols[1:])}))
                    if len(out) == k:
                        break
        return out

    def hybrid_search(self, q, query, k=10, flt=None, mode="any", refine=True, vector_weight=1.0,
                      keyword_weight=1.0, coarse=None, probe=None):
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
        by_keyword = self.keyword_search(query, depth, flt, mode)          # kiểm tra đầu vào từ khoá trước khi quét card
        by_vector = self._ask(v, depth, flt, refine, coarse, probe)[0]
        try:
            return fuse(by_vector, by_keyword, k, vw, kw)
        except KeywordError as e:
            raise BadRequest(str(e)) from None

    def _check_approx(self, coarse, probe):
        for name, value in (("coarse", coarse), ("probe", probe)):
            if value is not None and (not is_int(value) or value < 1):
                raise BadRequest(f"{name} phải là số nguyên dương")
        if probe is not None and self.clusters is None:
            raise BadRequest(f"bộ sưu tập {self.name} chưa gom cụm nên không dùng được probe")

    def _ask(self, vectors, k, flt, refine, coarse=None, probe=None):
        self._check_approx(coarse, probe)
        b = self.bounds(flt)
        if b is None or k <= 0 or self.scale is None:          # chưa ghi lô nào: không có gì để tìm
            return [[] for _ in vectors]
        k = min(int(k), MAX_K)
        coarse = None if coarse is None else min(int(coarse), COARSE_MAX)
        self._heal()
        jobs = [Query(v, K.query_code(v, self.scale, self.words), b, k, refine, coarse, probe) for v in vectors]
        step = self.db.max_batch
        for lo in range(0, len(jobs), step):         # từng lượt một: không giữ ứng viên thô của mọi câu cùng lúc
            part = jobs[lo:lo + step]
            self.combiner.submit(part)
            for ask in part:
                if ask.pending is not None:          # ngoài khoá chung: lượt quét sau chạy gối lên phần này
                    self._finish(ask, *ask.pending)
                    ask.pending = None
        return [j.out for j in jobs]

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
        for group in ([a for a in batch if a.bits is None], [a for a in batch if a.bits is not None]):
            if group:
                self._answer_group(group)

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
                    if all(p[4] is not None for p in part):      # card đã chấm float32: không còn phải đọc đoạn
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
        Chỉ được gọi ngoài self.lock khi mọi phần đã có điểm float32 (không phải đọc vector của đoạn)."""
        found = self._merge(part, ask.c_max)
        while not self._settle(ask, cols, *found):
            pass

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
        limit: chỉ cần `limit` hàng đầu (c không bao giờ vượt c_max); bỏ hàng có điểm dưới điểm thứ `limit`, giữ
        mọi hàng đồng điểm với nó nên thứ tự (điểm, id) của phần giữ lại không đổi."""
        if not part:
            return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.int32)
        pos, val, ids, segs, *exact = (None if a[0] is None else np.concatenate(a) for a in zip(*part))
        if limit is not None and len(val) > limit:
            keep = np.flatnonzero(val >= np.partition(val, len(val) - limit)[len(val) - limit])
            pos, val, ids, segs = pos[keep], val[keep], ids[keep], segs[keep]
            exact = [None if e is None else e[keep] for e in exact]
        order = np.lexsort((ids, -val.astype(np.int64)))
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
        top = np.lexsort((ids[:m], -score))[:ask.k]
        if ask.refine and m >= ask.c and ask.c < ask.c_max and int(top.max()) >= EDGE * m:
            ask.c = min(2 * ask.c, ask.c_max)
            return False
        for t in top:
            s, p = segs[t], pos[t]
            ask.out.append(dict(id=int(ids[t]), score=float(score[t]),
                                columns={n: int(x) for n, x in zip(self.columns, cols[s][1:, p])}))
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
        with self.lock:
            segs = [(s, s.used) for s in self.segments]
            caps = [s.cap for s in self.segments]
            for s, _ in segs:
                s.vec.flush()
            header = json.dumps(dict(seq=self.applied_seq, gen=self.gen, dim=self.dim, words=self.words,
                                     ncols=len(self.columns), scale=self.scale, seg_rows=self.seg_rows,
                                     dead=self.dead, used=[u for _, u in segs], caps=caps,
                                     clusters=None if self.clusters is None else self.clusters[0],
                                     parts=[s.part for s, _ in segs])).encode()
            tmp = self.dir / "snapshot.tmp"
            with open(tmp, "wb") as f:
                crc = _crc_write(f, MAGIC + struct.pack("<I", len(header)) + header, 0)
                for s, u in segs:
                    for arr in (s.ids[:u], s.cols[:, :u], s.codes[:, :u]):
                        crc = _crc_write(f, np.ascontiguousarray(arr).tobytes(), crc)
                f.write(struct.pack("<I", crc))
                f.flush()
                os.fsync(f.fileno())
            seq = self.applied_seq
        for s, _ in segs:
            _fsync(s.path)
        replace_file(tmp, self.dir / "snapshot.bin")
        _fsync_dir(self.dir)
        self.snap_seq = seq
        return dict(seq=seq, bytes=(self.dir / "snapshot.bin").stat().st_size)

    def _load_snapshot(self):
        path = self.dir / "snapshot.bin"
        data = path.read_bytes()
        if len(data) < len(MAGIC) + 8 or data[:len(MAGIC)] != MAGIC:
            raise ValueError("sai dấu nhận dạng")
        if zlib.crc32(data[:-4]) != struct.unpack("<I", data[-4:])[0]:
            raise ValueError("CRC32 không khớp")
        n = struct.unpack("<I", data[len(MAGIC):len(MAGIC) + 4])[0]
        at = len(MAGIC) + 4
        h = json.loads(data[at:at + n])
        at += n
        if (h["dim"], h["words"], h["ncols"], h["scale"], h["seg_rows"]) != (
                self.dim, self.words, len(self.columns), self.scale, self.seg_rows):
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
        ncols = len(self.columns)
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
            self.where.update(zip(seg.ids[live].tolist(), ((si, int(p)) for p in live)))
        self.dead = h["dead"]
        self.applied_seq = self.snap_seq = h["seq"]

    def _drop_index(self):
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
                    touched = self._swap_generation(new, where, gen)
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
        """Thay các đoạn cũ bằng thế hệ mới (gọi dưới self.lock); trả về số id bị ghi/xoá trong lúc dựng."""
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
        for seg in old:
            seg.close()
        return len(touched)

    def _build_generation(self, plan, gen, new):
        """Chép các hàng sống vào các đoạn thế hệ gen (thêm vào `new`); trả về id -> (đoạn, hàng). Có chia nhóm thì
        mỗi nhóm có đoạn riêng (các giá trị nhiều hàng nhất, tối đa MAX_PARTS; phần dư vào nhóm chung None)."""
        ncols = len(self.columns)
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

    def close(self, snapshot=True):
        with self.maint, self.wlock:
            if self.closed:
                return
            if snapshot and not self.stale and self.applied_seq > self.snap_seq:
                self._write_snapshot()
            with self.lock:
                self.closed = True
                for seg in self.segments:
                    self.db.unplace(seg)
                    seg.close()
                self.segments = []
            with self.idle:
                self.idle.wait_for(lambda: not self.readers)
            self.store.close()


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
