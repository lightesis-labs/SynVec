"""Đo đọc dữ liệu vector từ SSD (bỏ bộ nhớ đệm của hệ điều hành) so với từ RAM.

Trả lời: nếu bản float32 (dùng để xếp lại 50 ứng viên) nằm trên SSD thay vì RAM thì mỗi truy vấn tốn thêm bao nhiêu,
và quét tuần tự cả kho từ SSD lên mất bao lâu (dựng lại / khởi động nguội).

Chạy: cd H:\\SynVec; python ssd_tier.py [--quick]
Chỉ Windows: mở tệp với FILE_FLAG_NO_BUFFERING nên mỗi lần đọc thật sự xuống đĩa (không trúng bộ nhớ đệm trang).
"""
import argparse
import ctypes
import json
import sys
import threading
import time
from pathlib import Path
from ctypes import wintypes

import numpy as np

import synvec_paths

BASE = synvec_paths.DATA / "base.npy"
SECTOR = 4096
SEED = 2026
K_ROWS = 50  # số ứng viên xếp lại mỗi truy vấn

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.CreateFileW.restype = wintypes.HANDLE
k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
k32.ReadFile.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                         wintypes.LPVOID]
k32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.POINTER(ctypes.c_longlong), wintypes.DWORD]
k32.CloseHandle.argtypes = [wintypes.HANDLE]
GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING = 0x80000000, 1, 3
NO_BUFFERING, RANDOM_ACCESS = 0x20000000, 0x10000000
INVALID = wintypes.HANDLE(-1).value


class Raw:
    """Đọc tệp không qua bộ nhớ đệm; mọi vị trí và độ dài phải chia hết cho SECTOR."""

    def __init__(self, path):
        self.h = k32.CreateFileW(str(path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING,
                                 NO_BUFFERING | RANDOM_ACCESS, None)
        if self.h == INVALID:
            raise OSError(ctypes.get_last_error(), "CreateFile")

    def read_at(self, offset, buf):
        assert offset % SECTOR == 0 and buf.nbytes % SECTOR == 0
        if not k32.SetFilePointerEx(self.h, offset, None, 0):
            raise OSError(ctypes.get_last_error(), "SetFilePointerEx")
        got = wintypes.DWORD(0)
        if not k32.ReadFile(self.h, buf.ctypes.data, buf.nbytes, ctypes.byref(got), None):
            raise OSError(ctypes.get_last_error(), "ReadFile")
        return got.value

    def close(self):
        k32.CloseHandle(self.h)


def aligned(nbytes):
    raw = np.empty(nbytes + SECTOR, dtype=np.uint8)
    skew = (-raw.ctypes.data) % SECTOR
    return raw[skew:skew + nbytes]


def pct(xs, p):
    return float(np.percentile(np.asarray(xs), p))


def fetch_rows(raw, rows, row_bytes, data_off, buf):
    """Đọc từng hàng (mỗi hàng quy về các sector chứa nó); trả về bản sao float32 để so với NumPy."""
    out = np.empty((len(rows), row_bytes // 4), dtype=np.float32)
    for i, r in enumerate(rows):
        a = data_off + int(r) * row_bytes
        lo = a // SECTOR * SECTOR
        hi = -(-(a + row_bytes) // SECTOR) * SECTOR
        view = buf[:hi - lo]
        raw.read_at(lo, view)
        out[i] = view[a - lo:a - lo + row_bytes].view(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    mm = np.load(BASE, mmap_mode="r")
    n, d = mm.shape
    row_bytes = d * 4
    data_off = mm.offset
    rng = np.random.default_rng(SEED)
    trials = 20 if args.quick else 200
    report = {"file": str(BASE), "rows": n, "dim": d, "row_bytes": row_bytes, "seed": SEED, "trials": trials}

    # 1) quét tuần tự cả tệp, 4 MB mỗi lần, không bộ nhớ đệm
    chunk = 4 << 20
    total = (n * row_bytes + data_off)
    total_aligned = total // SECTOR * SECTOR
    limit = total_aligned if not args.quick else min(total_aligned, 512 << 20)
    buf = aligned(chunk)
    raw = Raw(BASE)
    t0 = time.perf_counter()
    done = 0
    while done < limit:
        want = min(chunk, limit - done)
        want = want // SECTOR * SECTOR
        if want == 0:
            break
        done += raw.read_at(done, buf[:want])
    seq_s = time.perf_counter() - t0
    raw.close()
    report["sequential"] = {"bytes": done, "seconds": seq_s, "GB_per_s": done / seq_s / 1e9}

    # 2) lấy ngẫu nhiên 50 hàng cho một truy vấn: một luồng, và nhiều luồng (mỗi luồng một tay nắm tệp)
    def one_query(raw_, rows, scratch):
        return fetch_rows(raw_, rows, row_bytes, data_off, scratch)

    queries = [rng.choice(n, K_ROWS, replace=False) for _ in range(trials)]
    raw = Raw(BASE)
    scratch = aligned(2 * SECTOR)
    lat = []
    for q in queries:
        t = time.perf_counter()
        got = one_query(raw, q, scratch)
        lat.append((time.perf_counter() - t) * 1e3)
    assert np.array_equal(got, np.asarray(mm[q])), "đọc nguội khác với bản trong RAM"
    raw.close()
    report["cold_50_rows_serial_ms"] = {"p50": pct(lat, 50), "p95": pct(lat, 95), "p99": pct(lat, 99)}

    # nhiều agent cùng đọc: W luồng, mỗi luồng làm lần lượt các truy vấn của mình
    par = {}
    for w in (2, 4, 8):
        lats = [[] for _ in range(w)]
        errs = []

        def work(i):
            try:
                r = Raw(BASE)
                s = aligned(2 * SECTOR)
                for q in queries[i::w]:
                    t = time.perf_counter()
                    one_query(r, q, s)
                    lats[i].append((time.perf_counter() - t) * 1e3)
                r.close()
            except Exception as e:  # noqa: BLE001
                errs.append(repr(e))

        ths = [threading.Thread(target=work, args=(i,)) for i in range(w)]
        t0 = time.perf_counter()
        [t.start() for t in ths]
        [t.join() for t in ths]
        wall = time.perf_counter() - t0
        assert not errs, errs
        flat = [x for l in lats for x in l]
        par[str(w)] = {"p50": pct(flat, 50), "p95": pct(flat, 95), "queries_per_s": len(flat) / wall}
    report["cold_50_rows_threads"] = par

    # 3) cùng việc đó nhưng từ RAM (mmap đã nóng) và từ mảng trong RAM
    _ = np.asarray(mm[:])  # đưa cả tệp vào bộ nhớ đệm trang
    lat = []
    for q in queries:
        t = time.perf_counter()
        _ = np.asarray(mm[np.sort(q)])
        lat.append((time.perf_counter() - t) * 1e3)
    report["warm_mmap_50_rows_ms"] = {"p50": pct(lat, 50), "p95": pct(lat, 95), "p99": pct(lat, 99)}

    print(json.dumps(report, ensure_ascii=False, indent=1))
    if not args.quick:
        with open(Path(__file__).parent / "results_ssd_tier.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
