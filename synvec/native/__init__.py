"""Đoạn mã máy quét chỉ mục trên CPU (scan.rs): tuỳ chọn, chỉ để nhanh hơn; không có thì dùng NumPy, kết quả y hệt.

Dựng một lần:  python -m synvec build-native        (cần rustc 1.89 trở lên; cài từ https://rustup.rs)
Thư viện đặt cạnh tệp này; SYNVEC_NATIVE_LIBRARY chỉ tới thư viện ở chỗ khác. Thư viện dựng từ bản cũ vẫn dùng được
để quét (scan); phần chọn ứng viên (select) khi đó đi đường NumPy cho tới khi dựng lại.
"""
import ctypes as C
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LIBRARY = HERE / {"win32": "synvec_scan.dll", "darwin": "libsynvec_scan.dylib"}.get(sys.platform, "libsynvec_scan.so")
ISA = ("thường", "avx2", "avx-vnni")    # mức tập lệnh của isa(), theo thứ tự trong scan.rs
# synvec_select xử lý từng khoảng hàng này một lần gọi: đủ lớn để phí gọi không đáng kể, đủ nhỏ để chia đều cho các lõi
SPAN = 32768
_lib = False   # chưa tìm


def load():
    """Thư viện đã dựng, hoặc None (dùng NumPy). Chỉ định bằng biến môi trường mà không mở được thì báo lỗi; thư viện
    mặc định bị hỏng thì ghi một dòng nhắc rồi dùng NumPy, vì kết quả không đổi."""
    global _lib
    if _lib is False:
        given = os.environ.get("SYNVEC_NATIVE_LIBRARY")
        if given is None and not LIBRARY.is_file():
            _lib = None
            return None
        try:
            lib = C.CDLL(given or str(LIBRARY))
            size, ptr = C.c_size_t, C.c_void_p
            lib.synvec_scan.argtypes = [ptr, size, size, ptr, size, ptr, size, size, size, C.c_int]
            lib.synvec_scan.restype = None
            if hasattr(lib, "synvec_select"):
                lib.synvec_select.argtypes = [ptr, size, size, ptr, size, ptr, size, size, ptr, ptr, ptr, size, size,
                                              C.c_int, ptr, ptr, size, ptr]
                lib.synvec_select.restype = None
                lib.synvec_isa.argtypes = [C.c_int]
                lib.synvec_isa.restype = C.c_int
            else:
                print(f"synvec: {Path(given or LIBRARY).name} dựng từ bản cũ; chạy `synvec build-native` để nhanh hơn",
                      file=sys.stderr)
        except (OSError, AttributeError) as e:
            if given is not None:
                raise
            print(f"synvec: không mở được {LIBRARY.name} ({e}); quét bằng NumPy", file=sys.stderr)
            lib = None
        _lib = lib
    return _lib


def can_select(lib):
    """Thư viện có phần chọn ứng viên không (False: chưa dựng hoặc dựng từ bản cũ)."""
    return lib is not None and hasattr(lib, "synvec_select")


def isa(lib, limit=-1):
    """Mức tập lệnh đang dùng (chỉ số trong ISA). limit >= 0: đặt trần cho cả tiến trình; chỉ để kiểm thử và đo."""
    return lib.synvec_isa(limit)


def _index_ok(codes, queries):
    return (codes.ndim == 2 and codes.flags.c_contiguous and queries.flags.c_contiguous and codes.dtype == np.uint32
            and queries.dtype == np.uint32 and queries.ndim == 2 and queries.shape[1] == codes.shape[0])


def scan(lib, codes, queries, out, first, end, hamming):
    """codes: [words, cap] uint32 liền khối; queries: [nq, words] uint32; out: [nq, >= end] int32, ghi cột first..end."""
    words, pitch = codes.shape
    nq, out_pitch = out.shape
    ok = (_index_ok(codes, queries) and out.flags.c_contiguous and out.dtype == np.int32 and len(queries) == nq
          and 0 <= first <= end <= min(pitch, out_pitch))
    if not ok:
        raise ValueError("mảng đưa vào quét sai hình dạng hoặc kiểu")
    lib.synvec_scan(codes.ctypes.data, pitch, words, queries.ctypes.data, nq, out.ctypes.data, out_pitch,
                    first, end, int(hamming))


def select(lib, codes, queries, used, cols, bounds, c, hamming=False, drop=None, run=map, span=SPAN):
    """Với mỗi câu j: (vị trí int64 tăng dần, điểm int32) của MỌI hàng trong `used` hàng đầu thoả bộ lọc và có điểm >=
    điểm lớn thứ c[j] (ít hơn c[j] hàng thoả thì lấy hết) — đúng tập mà kernels.pick chọn từ mảng điểm đã lọc.

    codes: [words, cap] uint32; queries: [nq, words] uint32; cols: [ncols, cap'] int32; bounds: [nq, ncols, 2] int32
    (thấp, cao); c: nq số nguyên >= 1. drop: None, hoặc cho mỗi câu None / mảng bool ít nhất `used` phần tử đánh dấu
    các hàng phải bỏ thêm (phần bộ lọc mà bounds không diễn tả được). run: hàm kiểu map để chia các khoảng `span` hàng cho nhiều luồng (ví dụ
    ThreadPoolExecutor.map); kết quả không phụ thuộc run hay span."""
    words, pitch = codes.shape
    nq = len(queries)
    bounds = np.ascontiguousarray(bounds, np.int32)
    wanted = np.asarray(c, np.int64)
    ok = (_index_ok(codes, queries) and cols.ndim == 2 and cols.flags.c_contiguous and cols.dtype == np.int32
          and bounds.shape == (nq, len(cols), 2) and wanted.shape == (nq,) and (wanted >= 1).all() and span >= 1
          and 0 <= used <= min(pitch, cols.shape[1], 2 ** 31 - 1))
    drop = [None] * nq if drop is None else list(drop)
    ok = ok and len(drop) == nq and all(d is None or (d.ndim == 1 and d.dtype == bool and d.flags.c_contiguous
                                                      and len(d) >= used) for d in drop)
    if not ok:
        raise ValueError("mảng đưa vào chọn ứng viên sai hình dạng hoặc kiểu")
    drops = (C.c_void_p * nq)(*[None if d is None else d.ctypes.data for d in drop])
    wanted = wanted.astype(np.uint64)
    spans = range(0, used, span)
    # mỗi khoảng ghi vào đúng phần của mình; ô không ghi tới thì hệ điều hành không cấp bộ nhớ thật
    rows, scores = np.empty((nq, used), np.int32), np.empty((nq, used), np.int32)
    counts = np.empty((len(spans), nq), np.uint64)

    def one(t):
        lo = spans[t]
        lib.synvec_select(codes.ctypes.data, pitch, words, queries.ctypes.data, nq, cols.ctypes.data, cols.shape[1],
                          len(cols), bounds.ctypes.data, drops, wanted.ctypes.data, lo, min(used, lo + span), int(hamming),
                          rows.ctypes.data, scores.ctypes.data, used, counts[t].ctypes.data)

    list(run(one, range(len(spans))))
    out = []
    for j in range(nq):
        parts = [slice(lo, lo + int(counts[t, j])) for t, lo in enumerate(spans)]
        pos = np.concatenate([rows[j, p] for p in parts] or [rows[j, :0]]).astype(np.int64)
        val = np.concatenate([scores[j, p] for p in parts] or [scores[j, :0]])
        most = int(wanted[j])
        if len(val) > most:                      # mỗi khoảng giữ c hàng đầu của nó: cắt lại theo điểm thứ c chung
            keep = val >= np.partition(val, len(val) - most)[len(val) - most]
            pos, val = pos[keep], val[keep]
        out.append((pos, val))
    return out


def build():
    """Dịch scan.rs bằng rustc. Windows không có bộ liên kết MSVC thì dùng bộ công cụ GNU tự kèm của Rust."""
    rustc = shutil.which("rustc")
    if rustc is None:
        candidate = Path.home() / ".cargo" / "bin" / ("rustc.exe" if os.name == "nt" else "rustc")
        if not candidate.is_file():
            raise RuntimeError("không thấy rustc; cài Rust từ https://rustup.rs rồi chạy lại")
        rustc = str(candidate)
    args, env = [rustc], os.environ.copy()
    link, cl = shutil.which("link.exe"), shutil.which("cl.exe")
    if os.name == "nt" and (link is None or cl is None or Path(link).parent != Path(cl).parent):
        toolchain = "stable-x86_64-pc-windows-gnu"
        rustup = str(Path(rustc).with_name("rustup.exe"))
        subprocess.run([rustup, "toolchain", "install", toolchain, "--profile", "minimal"], check=True)
        args.append("+" + toolchain)
        sysroot = subprocess.check_output([rustc, "+" + toolchain, "--print", "sysroot"], text=True).strip()
        tools = Path(sysroot) / "lib" / "rustlib" / "x86_64-pc-windows-gnu" / "bin"
        env["PATH"] = str(tools / "self-contained") + os.pathsep + str(tools / "gcc-ld") + os.pathsep + env["PATH"]
        args += ["-C", "linker=x86_64-w64-mingw32-gcc.exe", "-C", "link-self-contained=yes"]
    with tempfile.TemporaryDirectory(dir=HERE) as work:   # trình liên kết để lại tệp phụ cạnh đầu ra
        partial = Path(work) / LIBRARY.name
        subprocess.run(args + ["--edition", "2021", "--crate-type", "cdylib", "--crate-name", "synvec_scan",
                               "-C", "opt-level=3", "-C", "panic=abort", "-C", "strip=symbols",
                               str(HERE / "scan.rs"), "-o", str(partial)], env=env, check=True)
        os.replace(partial, LIBRARY)
    return LIBRARY
