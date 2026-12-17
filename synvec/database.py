"""Một máy chủ dữ liệu SynVec: nhiều dự án (tenant), mỗi dự án nhiều bộ sưu tập; dùng chung một card.

Cách đặt đoạn chỉ mục (giống hệt kết quả ở cả ba cách):
  resident - đoạn nằm sẵn trên card (khi còn trong hạn mức gpu_budget_bytes);
  streamed - đoạn vượt hạn mức: mỗi câu hỏi chép đoạn từ RAM lên vùng tạm của card rồi chấm;
  cpu      - không có card (gpu=None): NumPy chấm cùng điểm nguyên.

Một thư mục là bộ sưu tập khi có data.db. Tạo và khôi phục dựng xong ở data.new rồi mới đổi tên thành data.db;
xoá thì đổi data.db thành data.dropped trước. Nên bị giết giữa chừng thì hoặc đã xong, hoặc còn phần dở mang hai
tên đó, được dọn ở lần mở sau.
Một bộ sưu tập không mở được chỉ làm hỏng chính nó: máy chủ vẫn chạy, bộ đó báo lỗi cho tới khi xoá.
"""
import ctypes as C
import math
import os
import re
import secrets
import shutil
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from . import graph
from . import kernels as K
from . import schema as S
from .collection import BadRequest, Collection, Unavailable, _fsync, check_scale, is_int, replace_file
from .lockfile import FolderLock
from .store import Store, vector_files

NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
# tên thiết bị của Windows: không tạo được thư mục/tệp mang các tên này (không phân biệt hoa thường)
DEVICE_NAMES = {"con", "prn", "aux", "nul"} | {f"{d}{i}" for d in ("com", "lpt") for i in range(1, 10)}
LEFTOVERS = ("data.new", "data.dropped")        # dấu của một thư mục đang tạo dở hoặc xoá dở
MAX_SEGMENT_ROWS = 1 << 24
REBALANCE_RATIO, REBALANCE_MIN = 2.0, 4.0     # đoạn ngoài card phải nóng gấp 2 lần đoạn trong card (+4) mới đáng đổi chỗ
SEGMENT_CODE_BYTES = 1 << 30        # mã 8 bit của một đoạn mặc định không quá mức này: vector càng dài đoạn càng ít hàng


def check_name(kind, name, path=True):
    """path=True: tên thành tên thư mục (dự án, bộ sưu tập, bản sao lưu)."""
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise BadRequest(f"tên {kind} chỉ gồm chữ, số, '_' hoặc '-' (1-64 ký tự)")
    if path and name.lower() in DEVICE_NAMES:
        raise BadRequest(f"tên {kind} {name} là tên thiết bị của hệ điều hành")
    return name


def check_segment_rows(n):
    if not is_int(n) or not 1 <= n <= MAX_SEGMENT_ROWS:
        raise BadRequest(f"segment_rows phải là số nguyên từ 1 đến {MAX_SEGMENT_ROWS}")
    return int(n)


def _dropped(ask, seg, used):
    """bool[used] các hàng câu này phải bỏ ngoài bounds (phần lọc còn lại, id bị loại trừ); None nếu không có."""
    skip = ask.skip.get(id(seg))
    if ask.residual is None and skip is None:
        return None
    out = np.zeros(used, bool) if ask.residual is None else ~S.mask(ask.residual, seg.cols[:, :used])
    if skip is not None:
        out[skip] = True
    return out


class Database:
    def __init__(self, root, gpu=0, gpu_budget_bytes=None, segment_rows=1 << 20, snapshot_every_s=60.0,
                 compact_ratio=0.3, keep_warm_ms=5.0, max_batch=K.DEFAULT_BATCH, keep_warm_idle_s=10.0,
                 result_cache=4096):
        """keep_warm_ms: trong keep_warm_idle_s giây sau câu hỏi gần nhất, cứ từng này mili giây gọi card một lần để nó
        không hạ xung nhịp (câu hỏi thưa khỏi trễ); hết cửa sổ đó thì để card nghỉ. 0: tắt.
        max_batch: trần số câu gộp vào một lượt quét (1 = xử lý từng câu, tối đa 16; mặc định 16, cỡ lượt thật tự chọn theo hàng chờ). Mỗi đoạn nằm
        trên card giữ sẵn 4 byte điểm cho mỗi hàng và mỗi câu trong lượt (lượt được làm tròn lên 1, 2, 4, 8, 16).
        result_cache: số kết quả tìm được mỗi bộ sưu tập nhớ lại (0 = tắt). Câu hỏi y hệt (vector, k, bộ lọc, tuỳ chọn)
        khi dữ liệu chưa đổi được trả ngay, giống hệt lần trước; ghi, xoá, dọn, đổi chương trình thì bỏ hết. Bộ có ttl không dùng."""
        if not is_int(result_cache) or result_cache < 0:
            raise BadRequest("result_cache phải là số nguyên từ 0 trở lên")
        self.result_cache = result_cache
        if not is_int(max_batch) or not 1 <= max_batch <= K.WIDTHS[-1]:
            raise BadRequest(f"max_batch phải là số nguyên từ 1 đến {K.WIDTHS[-1]}")
        self.max_batch = int(max_batch)
        self.keep_warm_idle_s = float(keep_warm_idle_s)
        self.last_query = -math.inf
        self.segment_rows = check_segment_rows(segment_rows)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            self.folder_lock = FolderLock(self.root)
        except OSError as e:
            raise BadRequest(f"thư mục dữ liệu {self.root} đang được mở ở nơi khác ({e})") from e
        try:
            self._start(gpu, gpu_budget_bytes, snapshot_every_s, compact_ratio, keep_warm_ms)
        except BaseException:                   # mở không thành thì không được giữ khoá thư mục
            self.folder_lock.close()
            raise

    def _start(self, gpu, gpu_budget_bytes, snapshot_every_s, compact_ratio, keep_warm_ms):
        self.compact_ratio = float(compact_ratio)
        self.gpu_lock = threading.Lock()
        self.gpu = self.kern = self.graph_kern = None
        self.ctx = C.c_void_p()
        self.gpu_used = 0
        self.stage = None                       # (d_codes, d_cols) vùng tạm cho đoạn chép lên theo câu hỏi
        self.with_vectors = []                  # các đoạn đang giữ cả vector float32 trên card
        if gpu is not None:
            from synbit.cuda import Gpu
            self.gpu = Gpu(int(gpu))
            self.gpu._ck(self.gpu.cu.cuCtxGetCurrent(C.byref(self.ctx)))
            self.kern = K.GpuKernels(self.gpu, self.max_batch)
            if gpu_budget_bytes is None:
                free, total = C.c_size_t(), C.c_size_t()
                self.gpu._ck(self.gpu.cu.cuMemGetInfo_v2(C.byref(free), C.byref(total)))
                gpu_budget_bytes = int(free.value * 0.7)
        self.budget = int(gpu_budget_bytes or 0)
        self.lock = threading.RLock()
        self.cols = {}
        self.broken = {}                        # (dự án, tên) -> lỗi khi mở
        self._tidy()
        for path in sorted(self.root.glob("*/*/data.db")):
            tenant, name = path.parent.parent.name, path.parent.name
            if NAME.fullmatch(tenant) and NAME.fullmatch(name):
                try:
                    self.cols[(tenant, name)] = Collection(self, path.parent, name)
                except Exception as e:          # một bộ hỏng không được chặn mọi dự án
                    self.broken[(tenant, name)] = f"{type(e).__name__}: {e}"
                    K.log(f"KHÔNG MỞ ĐƯỢC bộ sưu tập {tenant}/{name}:", self.broken[(tenant, name)])
        self.stop = threading.Event()
        self.threads = []
        if snapshot_every_s:
            self.threads.append(threading.Thread(target=self._housekeeping, args=(float(snapshot_every_s),),
                                                 daemon=True, name="synvec-housekeeping"))
        if keep_warm_ms and self.gpu is not None:
            self.threads.append(threading.Thread(target=self._keep_warm, args=(keep_warm_ms / 1000.0,),
                                                 daemon=True, name="synvec-keep-warm"))
        for t in self.threads:
            t.start()

    # ---------- bộ sưu tập ----------
    def _tidy(self):
        """Dọn phần dở của lần chạy trước (đã giữ khoá thư mục nên không ai đang dùng). Chỉ đụng thư mục mang dấu
        của SynVec hoặc thư mục rỗng."""
        for tenant in [p for p in self.root.iterdir() if p.is_dir() and NAME.fullmatch(p.name)]:
            for folder in [p for p in tenant.iterdir() if p.is_dir() and NAME.fullmatch(p.name)]:
                if not (folder / "data.db").exists() and any((folder / n).exists() for n in LEFTOVERS):
                    try:
                        self._sweep(folder)
                    except OSError as e:
                        K.log("chưa dọn được", folder, e)
                elif not any(folder.iterdir()):
                    folder.rmdir()
            if not any(tenant.iterdir()):
                tenant.rmdir()

    def _sweep(self, folder):
        """Xoá một thư mục dở; dấu xoá sau cùng để bị ngắt giữa chừng vẫn nhận ra."""
        for p in folder.iterdir():
            if p.name not in LEFTOVERS:
                shutil.rmtree(p) if p.is_dir() else p.unlink()
        for name in LEFTOVERS:
            (folder / name).unlink(missing_ok=True)
        folder.rmdir()

    def _remove(self, folder):
        """Bộ sưu tập biến mất ngay khi data.db đổi tên; sau đó mới xoá tệp."""
        if (folder / "data.db").exists():
            replace_file(folder / "data.db", folder / "data.dropped")
        try:
            self._sweep(folder)
            if not any(folder.parent.iterdir()):       # dự án không còn bộ nào: nhả luôn tên dự án
                folder.parent.rmdir()
        except OSError as e:
            K.log("chưa xoá hết", folder, "- lần mở sau dọn tiếp:", e)

    def _claim(self, tenant, name):
        """Thư mục trống cho bộ sưu tập mới. Windows và macOS coi 'KB' và 'kb' là một thư mục nên tên chỉ khác
        hoa/thường bị từ chối ở mọi hệ (dữ liệu còn mang đi được)."""
        parent = self.root
        for kind, part in (("dự án", tenant), ("bộ sưu tập", name)):
            for other in os.listdir(parent) if parent.is_dir() else ():
                if other != part and other.lower() == part.lower():
                    raise BadRequest(f"tên {kind} {part} chỉ khác chữ hoa/thường với {other}")
            parent = parent / part
        if (parent / "data.db").exists():
            raise BadRequest(f"đã có bộ sưu tập {name}; xoá trước")
        if parent.exists() and any(parent.iterdir()):
            if not any((parent / n).exists() for n in LEFTOVERS):
                raise BadRequest(f"thư mục {parent} đang có tệp không phải của bộ sưu tập")
            self._sweep(parent)
        return parent

    def _install(self, tenant, name, build):
        """build(đường dẫn) dựng xong tệp dữ liệu rồi đổi tên thành data.db và mở. Gọi dưới self.lock."""
        folder = self._claim(tenant, name)
        folder.mkdir(parents=True, exist_ok=True)
        try:
            build(folder / "data.new")
            replace_file(folder / "data.new", folder / "data.db")
            col = Collection(self, folder, name)
        except BaseException:
            self._remove(folder)
            raise
        self.cols[(tenant, name)] = col
        return col

    def create(self, tenant, name, dim, columns=(), normalize=False, scale=None, segment_rows=None, replica_of=None,
               lineage=None, partition_by=None, ttl=False):
        """columns: tên cột số, hoặc {"name": ..., "type": "text" | "tags"[, "max": M]} (xem schema.py). ttl=True: mỗi
        hàng ghi được kèm số giây sống (ttl_s), quá hạn thì không còn tìm thấy.
        lineage: mã nhận dạng dòng dữ liệu; bản sao giữ mã của nguồn để phát hiện nguồn bị tạo lại/khôi phục.
        partition_by: tên một cột số hoặc cột chữ; các hàng cùng giá trị cột đó nằm chung đoạn để câu hỏi có lọc theo cột bỏ qua cả đoạn
        (kết quả không đổi, chỉ nhanh hơn). Không đổi được sau khi tạo."""
        check_name("dự án", tenant)
        check_name("bộ sưu tập", name)
        schema = S.Schema.create(columns, ttl, check_name)
        if partition_by is not None and (not isinstance(partition_by, str) or partition_by not in schema.columns
                                         or schema.columns[partition_by].type == "tags"):
            raise BadRequest("partition_by phải là tên một cột số hoặc cột chữ trong columns")
        if not is_int(dim) or not 1 <= dim <= K.MAX_DIM:
            raise BadRequest(f"dim phải từ 1 đến {K.MAX_DIM}")
        if not isinstance(normalize, (bool, np.bool_)):
            raise BadRequest("normalize phải là true hoặc false")
        if segment_rows is None:
            segment_rows = max(1, min(self.segment_rows, SEGMENT_CODE_BYTES // (4 * -(-int(dim) // 4))))
        meta = dict(dim=int(dim), **schema.meta(), normalize=bool(normalize), scale=check_scale(scale),
                    segment_rows=check_segment_rows(segment_rows),
                    replica_of=replica_of, lineage=lineage or secrets.token_hex(8), created=time.time())
        if partition_by is not None:
            meta["partition_by"] = partition_by

        def build(path):
            store = Store(path)
            try:
                store.set_meta(**meta)
            finally:
                store.close()

        with self.lock:
            if (tenant, name) in self.cols or (tenant, name) in self.broken:
                raise BadRequest(f"đã có bộ sưu tập {name}")
            return self._install(tenant, name, build)

    def get(self, tenant, name):
        col = self.cols.get((tenant, name))
        if col is None:
            reason = self.broken.get((tenant, name))
            if reason is not None:
                raise Unavailable(f"bộ sưu tập {name} không mở được: {reason}")
            raise KeyError(f"không có bộ sưu tập {name}")
        return col

    def list(self, tenant):
        return sorted(n for t, n in [*self.cols, *self.broken] if t == tenant)

    def drop(self, tenant, name):
        with self.lock:
            key = (tenant, name)
            if key not in self.cols and key not in self.broken:
                raise KeyError(f"không có bộ sưu tập {name}")
            col = self.cols.pop(key, None)
            if col is not None:
                col.close(snapshot=False)
            try:
                self._remove(self.root / tenant / name)
            except OSError as e:                    # còn tệp bị giữ: vẫn liệt kê để xoá lại được
                self.broken[key] = f"xoá dở: {e}"
                raise
            self.broken.pop(key, None)

    def backup(self, tenant, name, dest):
        """Thư mục sao lưu: data.db nhất quán (SQLite online backup) và các tệp vector nó trỏ tới. data.db được đặt tên
        sau cùng nên sao lưu bị ngắt giữa chừng không bị nhầm là bản hoàn chỉnh. Khôi phục bằng restore()."""
        col = self.get(tenant, name)
        dest = Path(dest)
        with col.maint:                              # xoá/đóng phải chờ sao lưu xong
            col._check_open()
            if dest.exists():
                raise BadRequest(f"đã có bản sao lưu {dest.name}")
            dest.mkdir(parents=True)
            seq, size = col.store.backup(dest / "data.tmp")
            replace_file(dest / "data.tmp", dest / "data.db")
            return dict(path=str(dest), seq=seq, bytes=size)

    def restore(self, tenant, name, src):
        check_name("dự án", tenant)
        check_name("bộ sưu tập", name)
        src = Path(src) / "data.db"
        if not src.is_file():
            raise BadRequest(f"không thấy {src}")

        def build(path):
            shutil.copyfile(src, path)                  # data.new có trước: bị giết sau đây thì lần mở sau dọn cả thư mục
            _fsync(path)
            for _, vectors in vector_files(src.parent):
                shutil.copyfile(vectors, path.parent / vectors.name)
                _fsync(path.parent / vectors.name)
            store = Store(path)
            try:
                meta = store.get_meta()
                # nguồn lùi về quá khứ nên các bản sao phải biết: đổi mã dòng trước khi đưa vào chỗ
                if "dim" in meta and not meta.get("replica_of"):
                    store.set_meta(lineage=secrets.token_hex(8))
            finally:
                store.close()

        with self.lock:
            if (tenant, name) in self.cols or (tenant, name) in self.broken:
                raise BadRequest(f"đã có bộ sưu tập {name}; xoá trước khi khôi phục")
            try:
                return self._install(tenant, name, build)
            except sqlite3.DatabaseError as e:
                raise BadRequest(f"bản sao lưu hỏng: {e}") from e

    # ---------- card ----------
    def _bind(self):
        self.gpu._ck(self.gpu.cu.cuCtxSetCurrent(self.ctx))

    def _score_bytes(self, seg):
        return 4 * K.width_for(self.max_batch) * seg.cap

    def _upload_index(self, seg, codes):
        """(mã, cột lọc, vùng điểm) trên card. Lỗi card thì nhả phần đã cấp rồi ném lại. Gọi dưới khoá card."""
        bufs = []
        try:
            for host in (codes, seg.cols):
                bufs.append(self.gpu.alloc(host.nbytes))
                bufs[-1].upload(host)
            bufs.append(self.gpu.alloc(self._score_bytes(seg)))
        except BaseException:
            for buf in bufs:
                buf.free()
            raise
        return bufs

    def place(self, seg):
        """Đưa đoạn lên card nếu còn hạn mức; không thì đoạn sẽ được chép lên theo từng câu hỏi."""
        if self.gpu is None or seg.d_codes is not None:
            return
        need = seg.codes.nbytes + seg.cols.nbytes + self._score_bytes(seg)
        from synbit.cuda import CudaError
        with self.gpu_lock:
            while self.gpu_used + need > self.budget and self._drop_vectors():
                pass
            if self.gpu_used + need > self.budget:
                return
            self._bind()
            while True:
                try:
                    bufs = self._upload_index(seg, seg.codes)
                    break
                except CudaError as e:      # card hết chỗ thật (dù còn hạn mức): bỏ bớt vector, không được thì chép tạm
                    if not self._drop_vectors():
                        K.log("card không nhận thêm đoạn, sẽ chép lên theo từng câu hỏi:", e)
                        return
            seg.d_codes, seg.d_cols, seg.d_scores = bufs
            seg.placed_bytes = need
            self.gpu_used += seg.placed_bytes
            self._place_vectors(seg)

    def grow(self, seg, cap):
        """Nới đoạn tới `cap` hàng. Đoạn đang nằm trên card và hạn mức đủ chứa cả bản cũ lẫn bản mới thì mã và vector
        đã có được chép sang vùng mới ngay trong card; không thì bỏ khỏi card rồi chép lại từ máy (chậm hơn nhiều, và
        câu tìm phải chờ vì người gọi giữ khoá chỉ mục)."""
        if self.gpu is not None and seg.d_codes is not None:
            self.unplace_bits(seg)
            with self.gpu_lock:
                if seg.d_codes is not None:             # bộ khác có thể vừa lấy chỗ của đoạn này
                    self._bind()
                    if self._grow_on_card(seg, cap):
                        return
        self.unplace(seg)
        seg.grow(cap)
        self.place(seg)

    def _grow_on_card(self, seg, cap):
        """True nếu đã nới cả trên máy lẫn trên card; False (chưa đổi gì) nếu không đủ chỗ. Gọi dưới khoá card."""
        import ctypes as C
        from synbit.cuda import CudaError
        words, used, old_cap = seg.codes.shape[0], seg.used, seg.cap
        had_vec = seg.d_vec is not None
        need = 4 * cap * (words + seg.cols.shape[0] + K.width_for(self.max_batch))
        vec_bytes = 4 * cap * seg.dim if had_vec else 0
        if (had_vec and cap * seg.dim >= 2 ** 31) or self.gpu_used + need + vec_bytes > self.budget:
            return False
        bufs = []
        try:
            for size in (4 * words * cap, 4 * seg.cols.shape[0] * cap, 4 * K.width_for(self.max_batch) * cap):
                bufs.append(self.gpu.alloc(size))
            if had_vec:
                bufs.append(self.gpu.alloc(vec_bytes))
        except CudaError:
            for buf in bufs:
                buf.free()
            return False
        cu, ck = self.gpu.cu, self.gpu._ck

        def copy(dst, dst_at, src, src_at, nbytes):
            if nbytes:
                ck(cu.cuMemcpyDtoD_v2(C.c_uint64(dst.ptr.value + dst_at), C.c_uint64(src.ptr.value + src_at),
                                      C.c_size_t(nbytes)))

        try:
            seg.grow(cap)
            ck(cu.cuMemsetD8_v2(bufs[0].ptr, C.c_ubyte(0), C.c_size_t(bufs[0].nbytes)))
            for w in range(words):                      # mã xếp [từ, hàng]: mỗi từ một đoạn liền
                copy(bufs[0], 4 * w * cap, seg.d_codes, 4 * w * old_cap, 4 * used)
            bufs[1].upload(seg.cols)
            if had_vec:
                copy(bufs[3], 0, seg.d_vec, 0, 4 * used * seg.dim)
            self.gpu.sync()
        except BaseException:
            for buf in bufs:
                buf.free()
            raise
        seg.cap = old_cap                               # vùng cũ được trừ khỏi hạn mức theo sức chứa cũ
        self._unplace_codes(seg)
        seg.cap = cap
        seg.d_codes, seg.d_cols, seg.d_scores = bufs[:3]
        seg.placed_bytes = need
        self.gpu_used += need
        if had_vec:
            seg.d_vec = bufs[3]
            self.gpu_used += vec_bytes
            self.with_vectors.append(seg)
        else:
            self._place_vectors(seg)
        return True

    def place_bits(self, col, seg):
        """Đưa chỉ mục 1 bit của đoạn lên card (ở lần tìm nén đầu tiên). Thiếu chỗ thì bỏ vector float32, rồi bỏ chỉ
        mục 8 bit của các đoạn nguội (gần đây không có câu chính xác nào quét tới); vẫn không đủ thì đoạn này được
        chép tạm theo từng câu. Gọi dưới col.lock."""
        if self.gpu is None or seg.d_bits is not None:
            return
        need = seg.bits.nbytes + seg.cols.nbytes + self._score_bytes(seg)
        from synbit.cuda import CudaError
        with self.gpu_lock:
            cold = sorted((s for s in col.segments if s.d_codes is not None and s.heat < REBALANCE_MIN),
                          key=lambda s: s.heat)
            vectors = sum(4 * s.cap * s.dim for s in self.with_vectors)
            if self.gpu_used + need - self.budget > vectors + sum(s.placed_bytes for s in cold):
                return
            self._bind()
            while self.gpu_used + need > self.budget and self._drop_vectors():
                pass
            while self.gpu_used + need > self.budget:
                self._unplace_codes(cold.pop(0))
            try:
                bufs = self._upload_index(seg, seg.bits)
            except CudaError as e:
                K.log("card không nhận chỉ mục 1 bit của đoạn, sẽ chép lên theo từng câu hỏi:", e)
                return
            seg.d_bits, seg.d_bcols, seg.d_bscores = bufs
            seg.bit_bytes = need
            self.gpu_used += need

    def rebalance(self, col):
        """Đoạn của col hay được quét mà đang nằm ngoài card (phải chép tạm mỗi câu) đổi chỗ với các đoạn nguội đang
        nằm trong card. Chỉ đổi chỗ ở mức tốc độ; kết quả không đổi. Mỗi lần nhiều nhất một đoạn nóng. Gọi dưới
        col.lock. Trả về số đoạn được đưa lên card."""
        if self.gpu is None:
            return 0
        outside = [s for s in col.segments if s.used and s.d_codes is None]
        if not outside:
            return 0
        hot = max(outside, key=lambda s: s.heat)
        need = hot.codes.nbytes + hot.cols.nbytes + self._score_bytes(hot)
        free = self.budget - self.gpu_used
        victims = []
        for seg in sorted((s for s in col.segments if s.d_codes is not None), key=lambda s: s.heat):
            if free >= need:
                break
            if hot.heat < REBALANCE_RATIO * seg.heat + REBALANCE_MIN:     # chưa đáng đổi: tránh đổi qua đổi lại
                return 0
            victims.append(seg)
            free += seg.placed_bytes + (4 * seg.cap * seg.dim if seg.d_vec is not None else 0)
        bitmaps = []                        # đoạn chính xác đang nóng được ưu tiên hơn chỉ mục 1 bit
        for seg in col.segments:
            if free >= need or hot.heat < REBALANCE_MIN:
                break
            if seg.d_bits is not None:
                bitmaps.append(seg)
                free += seg.bit_bytes
        if free < need or (not victims and hot.heat < REBALANCE_MIN):
            return 0
        for seg in victims:
            self.unplace_codes(seg)
        for seg in bitmaps:
            self.unplace_bits(seg)
        self.place(hot)
        return int(hot.d_codes is not None)

    def _place_vectors(self, seg):
        """Sau chỉ mục, nếu còn hạn mức thì giữ luôn vector float32 trên card để chấm lại không phải đọc RAM. Gọi
        dưới khoá card."""
        from synbit.cuda import CudaError
        count = seg.cap * seg.dim
        if count >= 2 ** 31 or self.gpu_used + 4 * count > self.budget:    # nhân đánh chỉ số bằng int32
            return
        buf = None
        try:
            buf = self.gpu.alloc(4 * count)
            if seg.used:
                buf.upload(seg.vec[:seg.used])
        except CudaError as e:
            if buf is not None:
                buf.free()
            K.log("card không nhận thêm vector, chấm lại trên CPU:", e)
            return
        seg.d_vec = buf
        self.gpu_used += 4 * count
        self.with_vectors.append(seg)

    def _drop_vectors(self):
        """Nhường chỗ cho chỉ mục: bỏ vector của một đoạn khỏi card. False khi không còn gì để bỏ. Gọi dưới khoá
        card."""
        if not self.with_vectors:
            return False
        self._bind()
        self._free_vectors(self.with_vectors[-1])
        return True

    def _free_vectors(self, seg):
        if seg.d_vec is not None:
            seg.d_vec.free()
            seg.d_vec = None
            self.gpu_used -= 4 * seg.cap * seg.dim
            self.with_vectors.remove(seg)

    def unplace(self, seg):
        """Bỏ mọi thứ của đoạn khỏi card."""
        self.unplace_codes(seg)
        self.unplace_bits(seg)

    def unplace_codes(self, seg):
        if seg.d_codes is None:
            return
        with self.gpu_lock:
            self._bind()
            self._unplace_codes(seg)

    def _unplace_codes(self, seg):
        """Gọi dưới khoá card."""
        self._free_vectors(seg)
        for buf in (seg.d_codes, seg.d_cols, seg.d_scores):
            buf.free()
        seg.d_codes = seg.d_cols = seg.d_scores = None
        self.gpu_used -= seg.placed_bytes

    def unplace_bits(self, seg):
        if seg.d_bits is None:
            return
        with self.gpu_lock:
            self._bind()
            for buf in (seg.d_bits, seg.d_bcols, seg.d_bscores):
                buf.free()
            seg.d_bits = seg.d_bcols = seg.d_bscores = None
            self.gpu_used -= seg.bit_bytes

    def sync_gpu(self, col, fresh, dead_by_seg):
        """Chép các hàng mới và cờ chết của các đoạn đang nằm trên card."""
        if self.gpu is None:
            return
        with self.gpu_lock:
            self._bind()
            kern = self.kern
            kern.begin()                        # xếp mọi lệnh chép rồi chờ card một lần
            for si, first, count in fresh:
                seg = col.segments[si]
                cols = seg.cols[:, first:first + count].view(np.uint32)
                if seg.d_codes is not None:
                    kern.upload_at(seg.d_codes, seg.cap, first, seg.codes[:, first:first + count], wait=False)
                    kern.upload_at(seg.d_cols, seg.cap, first, cols, wait=False)
                    if seg.d_vec is not None:       # một "cột" dài cap * dim: hàng nối hàng
                        block = np.ascontiguousarray(seg.vec[first:first + count]).view(np.uint32).reshape(1, -1)
                        kern.upload_at(seg.d_vec, seg.cap * seg.dim, first * seg.dim, block, wait=False)
                if seg.d_bits is not None:
                    kern.upload_at(seg.d_bits, seg.cap, first, seg.bits[:, first:first + count], wait=False)
                    kern.upload_at(seg.d_bcols, seg.cap, first, cols, wait=False)
            for si, at in dead_by_seg.items():
                seg = col.segments[si]
                for d_cols in (seg.d_cols, seg.d_bcols):
                    if d_cols is not None:
                        kern.scatter_i32(d_cols, seg.cols.size, np.array(at, np.int32),
                                         np.zeros(len(at), np.int32), wait=False)
            kern.finish()

    def card_candidates(self, segments, batch):
        """Đường tìm chính trên card: mỗi đoạn chấm + lọc, chọn ứng viên cho c tối đa của từng câu (và chấm lại
        float64 khi mọi đoạn có vector trên card) chỉ bằng cách xếp lệnh; các đoạn nằm sẵn chờ card một lần chung.
        Trả về, cho mỗi đoạn, [(vị trí, điểm 8 bit, điểm float64 | None) cho mỗi câu]; None nếu phải đi đường dự phòng
        (hoà quá nhiều)."""
        self.last_query = time.monotonic()
        m, kern = len(batch), self.kern
        bits, qcodes = self._queries(batch)
        bounds = [a.bounds for a in batch]
        wants = np.array([a.c_max for a in batch], np.int32)
        expect = int(wants.max()) + 64
        with self.gpu_lock:
            self._bind()
            # xét trong khoá card: bộ sưu tập khác có thể vừa bỏ vector của đoạn này để lấy chỗ
            exact = all(s.d_vec is not None for s in segments)
            q64 = np.stack([a.q64 for a in batch]) if exact else None
            kern.begin()
            out, queued = [None] * len(segments), []       # queued: đoạn đã xếp lệnh, ô k giữ kết quả của queued[k]

            def collect():
                if queued:
                    kern.finish()
                for slot, i in enumerate(queued):
                    out[i] = kern.fetch(slot, m, expect, exact)
                queued.clear()

            for i, seg in enumerate(segments):
                if len(queued) == K.SLOTS:
                    collect()
                slot = len(queued)
                host, d_codes, d_cols, d_scores = self._index(seg, bits)
                posts = [a.post(seg) for a in batch]
                if d_codes is None:              # vùng chép tạm dùng chung: phải lấy kết quả trước đoạn sau
                    d_codes, d_cols = self._staging(host, seg.cols)
                    scan = kern.scores(d_codes, d_cols, seg.cap, seg.used, qcodes, bounds, wait=False, bits=bits,
                                       posts=posts)
                    # vector của đoạn vẫn có thể đang trên card (chỉ mục 1 bit thì chép tạm): chấm lại như đoạn khác
                    kern.queue(slot, scan, wants, seg.d_vec if exact else None, seg.dim, q64)
                    kern.finish()
                    out[i] = kern.fetch(slot, m, expect, exact)
                else:
                    scan = kern.scores(d_codes, d_cols, seg.cap, seg.used, qcodes, bounds, d_scores, wait=False,
                                       bits=bits, posts=posts)
                    kern.queue(slot, scan, wants, seg.d_vec if exact else None, seg.dim, q64)
                    queued.append(i)
            collect()
        return None if any(o is None for o in out) else out

    @staticmethod
    def _queries(batch):
        """(dùng chỉ mục 1 bit?, mã các câu) cho một lượt; một lượt chỉ gồm một loại."""
        if batch[0].bits is None:
            return False, np.stack([a.qcode for a in batch])
        return True, np.stack([a.bits for a in batch])

    @staticmethod
    def _index(seg, bits):
        """(mảng trên máy, mã trên card, cột trên card, vùng điểm trên card) của chỉ mục 1 bit hoặc 8 bit."""
        if bits:
            return seg.bits, seg.d_bits, seg.d_bcols, seg.d_bscores
        return seg.codes, seg.d_codes, seg.d_cols, seg.d_scores

    def segment_candidates(self, seg, batch, todo, memo):
        """Với mỗi câu batch[i], i trong todo: (vị trí, điểm int8) các hàng có điểm >= điểm thứ c của câu đó trong
        đoạn (đã bỏ hàng chết / không thoả). Cả lượt quét đoạn một lần. memo (riêng cho một lượt): giữ điểm đã
        chấm để lần nới c sau không chấm lại (CPU: ứng viên cho c tối đa, hoặc mảng điểm khi có chương trình điểm; trên
        card: nằm ở d_scores của đoạn; đoạn chép tạm
        thì chấm lại các câu còn phải nới)."""
        self.last_query = time.monotonic()
        used = seg.used
        bits, qcodes = self._queries(batch)
        if self.gpu is None:
            found = memo.get(id(seg))
            if any(a.rank is not None for a in batch):      # chương trình điểm đọc điểm của mọi hàng: giữ cả mảng
                if found is None:
                    score = K.cpu_hamming if bits else K.cpu_scores
                    found = memo[id(seg)] = score(seg.bits if bits else seg.codes, used, qcodes)
                    for row, ask in zip(found, batch):
                        K.cpu_keep(row, seg.cols, used, ask.bounds)
                        drop = _dropped(ask, seg, used)
                        if drop is not None:
                            row[drop] = K.LOWEST
                        if ask.rank is not None:
                            ask.rank.cpu_first_round(row, seg.cols, used)
                out = []
                for i in todo:
                    pos = K.pick(found[i], seg.ids[:used], batch[i].c)
                    out.append((pos, found[i][pos]))
                return out
            if found is None:                               # chấm, lọc và chọn một lượt cho c tối đa của từng câu
                found = memo[id(seg)] = K.cpu_candidates(
                    seg.bits if bits else seg.codes, used, qcodes, seg.cols, [a.bounds for a in batch],
                    [a.c_max for a in batch], bits, [_dropped(a, seg, used) for a in batch])
            out = []
            for i in todo:
                pos, val = found[i]
                keep = K.pick(val, seg.ids[pos], batch[i].c)
                out.append((pos[keep], val[keep]))
            return out
        with self.gpu_lock:
            self._bind()
            host, d_codes, d_cols, d_scores = self._index(seg, bits)
            if d_codes is None:
                d_codes, d_cols = self._staging(host, seg.cols)
                scan = self.kern.scores(d_codes, d_cols, seg.cap, used, qcodes[todo],
                                        [batch[i].bounds for i in todo], bits=bits,
                                        posts=[batch[i].post(seg) for i in todo])
                rows = range(len(todo))
            else:
                scan = memo.get(id(seg))
                if scan is None:
                    scan = memo[id(seg)] = self.kern.scores(
                        d_codes, d_cols, seg.cap, used, qcodes, [a.bounds for a in batch], d_scores, bits=bits,
                        posts=[a.post(seg) for a in batch])
                rows = todo
            found = self.kern.candidates(scan, rows, [batch[i].c for i in todo])
        out = []
        for i, (pos, val) in zip(todo, found):
            keep = K.pick(val, seg.ids[pos], batch[i].c)
            out.append((pos[keep], val[keep]))
        return out

    def _staging(self, codes, cols):
        need = (codes.nbytes, cols.nbytes)
        if self.stage is None or self.stage[0].nbytes < need[0] or self.stage[1].nbytes < need[1]:
            old, self.stage = self.stage, None
            for buf in old or ():
                buf.free()
            first = self.gpu.alloc(need[0])
            try:
                self.stage = (first, self.gpu.alloc(need[1]))
            except BaseException:
                first.free()
                raise
        # chép cả đoạn trong một lần: đoạn lớn dần gấp đôi nên phần trống < một nửa; chép từng phần đã dùng
        # buộc gom lại thành mảng liền trên CPU (768 MB ở 1 triệu hàng) và chậm hơn nhiều
        self.stage[0].upload(codes)
        self.stage[1].upload(cols)
        return self.stage

    # ---------- việc nền ----------
    def _housekeeping(self, every):
        while not self.stop.wait(every):
            for col in list(self.cols.values()):
                if col.closed:
                    continue
                try:
                    col.purge_expired()
                    col.reclaim()
                    slots = sum(s.used for s in col.segments)
                    if slots and col.dead > self.compact_ratio * slots and col.compacting is None:
                        col.compact()
                    elif col.stale or col.applied_seq > col.snap_seq:
                        col.snapshot()
                except Exception as e:          # việc nền không được chết im lặng: ghi lại rồi thử lần sau
                    K.log("housekeeping", col.name, repr(e))

    def _keep_warm(self, period):
        """Giữ card không hạ xung nhịp khi agent hỏi thưa (đổi lại card bận thêm trong lúc còn người hỏi). Xem
        SO_VOI_REDIS.md mục 7."""
        zero = None
        while not self.stop.wait(period):
            if time.monotonic() - self.last_query > self.keep_warm_idle_s:
                continue
            segs = [s for c in list(self.cols.values()) for s in c.segments if s.d_codes is not None and s.used]
            if not segs:
                continue
            seg = max(segs, key=lambda s: s.used)
            if zero is None or len(zero) != 4 * seg.codes.shape[0]:
                zero = np.zeros(4 * seg.codes.shape[0], np.int32)
            bounds = np.tile(np.array([[K.I32_MIN, K.I32_MAX]], np.int32), (seg.cols.shape[0], 1))
            with self.gpu_lock:
                if seg.d_codes is None:
                    continue
                self._bind()
                self.kern.scores(seg.d_codes, seg.d_cols, seg.cap, seg.used, zero[None], [bounds])

    def close(self):
        self.stop.set()
        for t in self.threads:
            t.join()
        with self.lock:
            for col in self.cols.values():
                col.close()
            self.cols = {}
        if self.gpu is not None:
            with self.gpu_lock:
                self._bind()
                if self.stage is not None:
                    for buf in self.stage:
                        buf.free()
                if self.graph_kern is not None:
                    self.graph_kern.close()
                self.kern.close()
        self.folder_lock.close()

    # ---------- chỉ mục đồ thị (gần đúng, xem graph.py) ----------
    def build_graph(self, built, codes):
        """Dựng đồ thị `built` từ mã [words, n], giữ nó trên card và trả các cạnh."""
        return self._put_graph(built, lambda: graph.build(self, self.graph_kern, built, codes))

    def load_graph(self, built, codes, edges):
        """Đưa đồ thị đã đọc từ đĩa lên card."""
        self._put_graph(built, lambda: graph.place(self, built, np.ascontiguousarray(codes.T), edges))

    def _put_graph(self, built, make):
        """Giữ chỗ cho đồ thị (tính vào hạn mức như một đoạn) rồi chạy make; lỗi thì trả chỗ."""
        from synbit.cuda import CudaError
        with self.gpu_lock:
            self._bind()
            while self.gpu_used + built.nbytes > self.budget and self._drop_vectors():
                pass
            if self.gpu_used + built.nbytes > self.budget:
                raise BadRequest(f"card không đủ chỗ cho đồ thị ({built.nbytes >> 20} MB)")
            self.gpu_used += built.nbytes
        try:
            with self.gpu_lock:
                self._bind()
                if self.graph_kern is None:
                    self.graph_kern = graph.Kernels(self.gpu, self.kern.status)
            return make()
        except BaseException as e:
            self.free_graph(built)
            if isinstance(e, CudaError):
                raise BadRequest(f"card không nạp được đồ thị: {e}") from e
            raise

    def free_graph(self, built):
        with self.gpu_lock:
            self._bind()
            built.free()
            self.gpu_used -= built.nbytes

    def search_graph(self, built, qcodes, size):
        with self.gpu_lock:
            self._bind()
            return built.search(self.gpu, self.kern, self.graph_kern, qcodes, size)

    def rerank_rows(self, seg, rows, q64):
        """Chấm lại float64 trên card các hàng rows[j] của đoạn cho câu j; None nếu vector của đoạn không trên card."""
        with self.gpu_lock:
            self._bind()
            if seg.d_vec is None:            # xét trong khoá card: có thể vừa bị bỏ để lấy chỗ
                return None
            return self.kern.rerank_rows(seg.d_vec, seg.dim, seg.used, rows, q64)
