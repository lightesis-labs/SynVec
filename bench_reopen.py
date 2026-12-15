"""Mở lại kho 1 triệu vector từ ảnh chụp: thời gian của Database(...) + lấy bộ sưu tập (tiến trình mới mỗi lần).

  python bench_reopen.py build  <thư_mục_kho>             # nạp 1 triệu Cohere, đóng (ghi ảnh chụp)
  python bench_reopen.py open   <thư_mục_kho> [--pkg D]   # mở lại 5 lần, mỗi lần một tiến trình; --pkg: thư mục chứa
                                                          # gói synvec bản đối chứng (git archive HEAD synvec)
"""
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter as clock

HERE = Path(__file__).resolve().parent

CHILD = r'''
import sys, time
t0 = time.perf_counter()
sys.path.insert(0, sys.argv[2]) if sys.argv[2] != "-" else None
import synvec_paths
from synvec import Database
import synvec
t1 = time.perf_counter()
db = Database(sys.argv[1], gpu=0, snapshot_every_s=0)
col = db.get("t", "c")
t2 = time.perf_counter()
info = col.info()
print(synvec.__file__, round(t1 - t0, 3), round(t2 - t1, 3), info["recovery"]["method"], info["rows"])
db.close()
'''


def main():
    mode, root = sys.argv[1], sys.argv[2]
    pkg = sys.argv[sys.argv.index("--pkg") + 1] if "--pkg" in sys.argv else "-"
    if mode == "build":
        sys.path.insert(0, str(HERE))
        import numpy as np
        import synvec_paths
        from synvec import Database
        base = np.load(synvec_paths.DATA / "base.npy", mmap_mode="r")
        db = Database(root, gpu=0, snapshot_every_s=0)
        col = db.create("t", "c", base.shape[1], [], normalize=True)
        t0 = clock()
        for lo in range(0, len(base), 20_000):
            col.upsert(list(range(lo, min(lo + 20_000, len(base)))), np.asarray(base[lo:lo + 20_000], np.float32))
        print("nạp", round(clock() - t0, 1), "s")
        db.close()
        return
    code = HERE / "_reopen_child.py"
    code.write_text(CHILD, encoding="utf-8")
    try:
        for _ in range(5):
            r = subprocess.run([sys.executable, str(code), root, pkg], capture_output=True, text=True, cwd=HERE if pkg == "-" else pkg)
            print(r.stdout.strip() or r.stderr.strip()[-400:], flush=True)
    finally:
        code.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
