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
import os
import re
import secrets
import shutil
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from . import kernels as K
from .collection import BadRequest, Collection, Unavailable, _fsync, check_scale, is_int, replace_file
from .lockfile import FolderLock
from .store import Store

NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
# tên thiết bị của Windows: không tạo được thư mục/tệp mang các tên này (không phân biệt hoa thường)
DEVICE_NAMES = {"con", "prn", "aux", "nul"} | {f"{d}{i}" for d in ("com", "lpt") for i in range(1, 10)}
LEFTOVERS = ("data.new", "data.dropped")        # dấu của một thư mục đang tạo dở hoặc xoá dở
MAX_SEGMENT_ROWS = 1 << 24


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


class Database:
    def __init__(self, root, gpu=0, gpu_budget_bytes=None, segment_rows=1 << 20, snapshot_every_s=60.0,
                 compact_ratio=0.3, keep_warm_ms=0, max_batch=K.WIDTHS[-1]):
        """max_batch: số câu hỏi đến cùng lúc được gộp vào một lượt quét (1 = xử lý từng câu). Mỗi đoạn nằm trên
        card giữ sẵn 4 byte điểm cho mỗi hàng và mỗi câu trong lượt."""
        if not is_int(max_batch) or not 1 <= max_batch <= K.WIDTHS[-1]:
            raise BadRequest(f"max_batch phải là số nguyên từ 1 đến {K.WIDTHS[-1]}")
        self.max_batch = int(max_batch)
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
        self.gpu = self.kern = None
        self.ctx = C.c_void_p()
        self.gpu_used = 0
        self.stage = None                       # (d_codes, d_cols) vùng tạm cho đoạn chép lên theo câu hỏi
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
               lineage=None):
        """lineage: mã nhận dạng dòng dữ liệu; bản sao giữ mã của nguồn để phát hiện nguồn bị tạo lại/khôi phục."""
        check_name("dự án", tenant)
        check_name("bộ sưu tập", name)
        if not isinstance(columns, (list, tuple)):
            raise BadRequest("columns phải là danh sách tên cột")
        cols = list(columns)
        for c in cols:
            check_name("cột", c, path=False)
        if len(set(cols)) != len(cols) or len(cols) > 60:
            raise BadRequest("tên cột trùng hoặc quá 60 cột")
        if not is_int(dim) or not 1 <= dim <= 1024:
            raise BadRequest("dim phải từ 1 đến 1024")
        if not isinstance(normalize, (bool, np.bool_)):
            raise BadRequest("normalize phải là true hoặc false")
        meta = dict(dim=int(dim), columns=cols, normalize=bool(normalize), scale=check_scale(scale),
                    segment_rows=self.segment_rows if segment_rows is None else check_segment_rows(segment_rows),
                    replica_of=replica_of, lineage=lineage or secrets.token_hex(8), created=time.time())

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
        """Thư mục sao lưu: data.db nhất quán (SQLite online backup). Khôi phục bằng restore()."""
        col = self.get(tenant, name)
        dest = Path(dest)
        with col.maint:                              # xoá/đóng phải chờ sao lưu xong
            col._check_open()
            if dest.exists():
                raise BadRequest(f"đã có bản sao lưu {dest.name}")
            dest.mkdir(parents=True)
            col.store.backup(dest / "data.db")
            return dict(path=str(dest), seq=col.store.seq, bytes=(dest / "data.db").stat().st_size)

    def restore(self, tenant, name, src):
        check_name("dự án", tenant)
        check_name("bộ sưu tập", name)
        src = Path(src) / "data.db"
        if not src.is_file():
            raise BadRequest(f"không thấy {src}")

        def build(path):
            shutil.copyfile(src, path)
            _fsync(path)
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

    def place(self, seg):
        """Đưa đoạn lên card nếu còn hạn mức; không thì đoạn sẽ được chép lên theo từng câu hỏi."""
        if self.gpu is None or seg.d_codes is not None:
            return
        scores = 4 * K.width_for(self.max_batch) * seg.cap
        need = seg.codes.nbytes + seg.cols.nbytes + scores
        from synbit.cuda import CudaError
        with self.gpu_lock:
            if self.gpu_used + need > self.budget:
                return
            self._bind()
            bufs = []
            try:
                for host in (seg.codes, seg.cols):
                    bufs.append(self.gpu.alloc(host.nbytes))
                    bufs[-1].upload(host)
                bufs.append(self.gpu.alloc(scores))
            except CudaError as e:          # card hết chỗ thật (dù còn hạn mức): đoạn này chạy kiểu chép tạm
                for buf in bufs:
                    buf.free()
                K.log("card không nhận thêm đoạn, sẽ chép lên theo từng câu hỏi:", e)
                return
            seg.d_codes, seg.d_cols, seg.d_scores = bufs
            seg.placed_bytes = need
            self.gpu_used += seg.placed_bytes

    def unplace(self, seg):
        if seg.d_codes is None:
            return
        with self.gpu_lock:
            self._bind()
            for buf in (seg.d_codes, seg.d_cols, seg.d_scores):
                buf.free()
            seg.d_codes = seg.d_cols = seg.d_scores = None
            self.gpu_used -= seg.placed_bytes

    def sync_gpu(self, col, fresh, dead_by_seg):
        """Chép các hàng mới và cờ chết của các đoạn đang nằm trên card."""
        if self.gpu is None:
            return
        with self.gpu_lock:
            self._bind()
            for si, first, count in fresh:
                seg = col.segments[si]
                if seg.d_codes is None:
                    continue
                self.kern.upload_at(seg.d_codes, seg.cap, first, seg.codes[:, first:first + count])
                self.kern.upload_at(seg.d_cols, seg.cap, first, seg.cols[:, first:first + count].view(np.uint32))
            for si, at in dead_by_seg.items():
                seg = col.segments[si]
                if seg.d_codes is None:
                    continue
                self.kern.scatter_i32(seg.d_cols, seg.cols.size, np.array(at, np.int32), np.zeros(len(at), np.int32))

    def segment_candidates(self, seg, batch, todo, memo):
        """Với mỗi câu batch[i], i trong todo: (vị trí, điểm int8) các hàng có điểm >= điểm thứ c của câu đó trong
        đoạn (đã bỏ hàng chết / không thoả). Cả lượt quét đoạn một lần. memo (riêng cho một lượt): giữ điểm đã
        chấm để lần nới c sau không chấm lại (CPU: mảng điểm; trên card: nằm ở d_scores của đoạn; đoạn chép tạm
        thì chấm lại các câu còn phải nới)."""
        used = seg.used
        if self.gpu is None:
            scores = memo.get(id(seg))
            if scores is None:
                scores = memo[id(seg)] = K.cpu_scores(seg.codes, used, np.stack([a.qcode for a in batch]))
                for row, ask in zip(scores, batch):
                    K.cpu_keep(row, seg.cols, used, ask.bounds)
            out = []
            for i in todo:
                pos = K.pick(scores[i], seg.ids[:used], batch[i].c)
                out.append((pos, scores[i][pos]))
            return out
        with self.gpu_lock:
            self._bind()
            if seg.d_codes is None:
                d_codes, d_cols = self._staging(seg)
                scan = self.kern.scores(d_codes, d_cols, seg.cap, used, np.stack([batch[i].qcode for i in todo]),
                                        [batch[i].bounds for i in todo])
                rows = range(len(todo))
            else:
                scan = memo.get(id(seg))
                if scan is None:
                    scan = memo[id(seg)] = self.kern.scores(
                        seg.d_codes, seg.d_cols, seg.cap, used, np.stack([a.qcode for a in batch]),
                        [a.bounds for a in batch], seg.d_scores)
                rows = todo
            found = self.kern.candidates(scan, rows, [batch[i].c for i in todo])
        out = []
        for i, (pos, val) in zip(todo, found):
            keep = K.pick(val, seg.ids[pos], batch[i].c)
            out.append((pos[keep], val[keep]))
        return out

    def _staging(self, seg):
        need = (seg.codes.nbytes, seg.cols.nbytes)
        if self.stage is None or self.stage[0].nbytes < need[0] or self.stage[1].nbytes < need[1]:
            old, self.stage = self.stage, None
            for buf in old or ():
                buf.free()
            codes = self.gpu.alloc(need[0])
            try:
                self.stage = (codes, self.gpu.alloc(need[1]))
            except BaseException:
                codes.free()
                raise
        # chép cả đoạn trong một lần: đoạn lớn dần gấp đôi nên phần trống < một nửa; chép từng phần đã dùng
        # buộc gom lại thành mảng liền trên CPU (768 MB ở 1 triệu hàng) và chậm hơn nhiều
        self.stage[0].upload(seg.codes)
        self.stage[1].upload(seg.cols)
        return self.stage

    # ---------- việc nền ----------
    def _housekeeping(self, every):
        while not self.stop.wait(every):
            for col in list(self.cols.values()):
                if col.closed:
                    continue
                try:
                    slots = sum(s.used for s in col.segments)
                    if slots and col.dead > self.compact_ratio * slots and col.compacting is None:
                        col.compact()
                    elif col.stale or col.applied_seq > col.snap_seq:
                        col.snapshot()
                except Exception as e:          # việc nền không được chết im lặng: ghi lại rồi thử lần sau
                    K.log("housekeeping", col.name, repr(e))

    def _keep_warm(self, period):
        """Giữ card không hạ xung nhịp khi agent hỏi thưa (đổi lại card bận thêm). Xem SO_VOI_REDIS.md mục 7."""
        zero = None
        while not self.stop.wait(period):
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
                self.kern.close()
        self.folder_lock.close()
