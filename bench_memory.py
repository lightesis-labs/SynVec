"""Đo RAM thật của tiến trình SynVec ở 1 triệu vector 768 chiều (Windows): sau khi mở, sau khi hỏi nhiều.

  python bench_memory.py build <thư_mục_kho>      # nạp 1 triệu Cohere (đóng = ghi ảnh chụp)
  python bench_memory.py run   <thư_mục_kho> [--gpu none]   # mở trong tiến trình mới, hỏi 16 luồng 5 giây mỗi bước, in RAM
Đọc: "riêng" = vùng nhớ chỉ tiến trình này giữ (PrivateUsage); "đang dùng" = working set (gồm cả trang tệp ánh xạ do
hệ điều hành giữ tạm và bỏ được khi cần); "tệp ánh xạ" = đang dùng - riêng (xấp xỉ).
"""
import ctypes
import ctypes.wintypes as wt
import json
import sys
import threading
from pathlib import Path
from time import perf_counter as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synvec_paths  # noqa: E402,F401
from synvec import Database  # noqa: E402


class PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]


def mem():
    k32, ps = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = wt.HANDLE
    ps.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
    m = PMC()
    m.cb = ctypes.sizeof(m)
    ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(m), m.cb)
    mb = lambda x: round(x / 2**20)
    return dict(dang_dung_mb=mb(m.WorkingSetSize), rieng_mb=mb(m.PrivateUsage), dinh_mb=mb(m.PeakWorkingSetSize))


def hammer(col, queries, threads, seconds):
    stop = clock() + seconds
    n = [0] * threads

    def run(i):
        k = i
        while clock() < stop:
            col.search(queries[k % len(queries)], 10)
            k += 1
            n[i] += 1
    ts = [threading.Thread(target=run, args=(i,)) for i in range(threads)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return round(sum(n) / seconds, 1)


def main():
    mode, root = sys.argv[1], sys.argv[2]
    gpu = None if "--gpu" in sys.argv and sys.argv[sys.argv.index("--gpu") + 1] == "none" else 0
    base = np.load(synvec_paths.DATA / "base.npy", mmap_mode="r")
    if mode == "build":
        db = Database(root, gpu=0, snapshot_every_s=0)
        col = db.create("t", "c", base.shape[1], [], normalize=True)
        for lo in range(0, len(base), 20_000):
            col.upsert(list(range(lo, min(lo + 20_000, len(base)))), np.asarray(base[lo:lo + 20_000], np.float32))
        db.close()
        return
    queries = np.load(synvec_paths.DATA / "queries.npy")[:64]
    out = dict(gpu=gpu, truoc_khi_mo=mem())
    db = Database(root, gpu=gpu, snapshot_every_s=0)
    col = db.get("t", "c")
    out["sau_khi_mo"] = mem()
    out["qps_16_luong"] = hammer(col, queries, 16, 5)
    out["sau_khi_hoi"] = mem()
    out["card_giu_vector_float32"] = sum(1 for s in col.segments if s.d_vec is not None)
    out["so_doan"] = len(col.segments)
    print(json.dumps(out, ensure_ascii=False))
    db.close()


if __name__ == "__main__":
    main()
