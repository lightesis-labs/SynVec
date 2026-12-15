"""Đoạn mã máy quét chỉ mục trên CPU (scan.rs): tuỳ chọn, chỉ để nhanh hơn; không có thì dùng NumPy, kết quả y hệt.

Dựng một lần:  python -m synvec build-native        (cần rustc; cài từ https://rustup.rs)
Thư viện đặt cạnh tệp này; SYNVEC_NATIVE_LIBRARY chỉ tới thư viện ở chỗ khác.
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
            size = C.c_size_t
            lib.synvec_scan.argtypes = [C.c_void_p, size, size, C.c_void_p, size, C.c_void_p, size, size, size,
                                        C.c_int]
            lib.synvec_scan.restype = None
        except (OSError, AttributeError) as e:
            if given is not None:
                raise
            print(f"synvec: không mở được {LIBRARY.name} ({e}); quét bằng NumPy", file=sys.stderr)
            lib = None
        _lib = lib
    return _lib


def scan(lib, codes, queries, out, first, end, hamming):
    """codes: [words, cap] uint32 liền khối; queries: [nq, words] uint32; out: [nq, >= end] int32, ghi cột first..end."""
    words, pitch = codes.shape
    nq, out_pitch = out.shape
    ok = (codes.flags.c_contiguous and queries.flags.c_contiguous and out.flags.c_contiguous
          and codes.dtype == np.uint32 and queries.dtype == np.uint32 and out.dtype == np.int32
          and queries.shape == (nq, words) and 0 <= first <= end <= min(pitch, out_pitch))
    if not ok:
        raise ValueError("mảng đưa vào quét sai hình dạng hoặc kiểu")
    lib.synvec_scan(codes.ctypes.data, pitch, words, queries.ctypes.data, nq, out.ctypes.data, out_pitch,
                    first, end, int(hamming))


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
