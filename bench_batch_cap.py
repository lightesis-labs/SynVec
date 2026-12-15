"""So lượt cố định 8 (cũ) với trần 16 tự chọn cỡ theo hàng chờ, xen kẽ (cùng lần chạy, loại nhiễu card dùng chung) trên 1 triệu vector 768 chiều.
Chạy: cd H:\\SynVec; python bench_batch_cap.py   -> results_batch_cap.json"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synvec_paths  # noqa: E402
from bench_concurrency import run  # noqa: E402
from synvec import Database  # noqa: E402

n = 1_000_000
base = np.load(synvec_paths.DATA / "base.npy", mmap_mode="r")[:n]
queries = np.load(synvec_paths.DATA / "queries.npy")[:64].astype(np.float32)
db = Database(Path(tempfile.mkdtemp(prefix="synvec_cap_")) / "db", gpu=0, snapshot_every_s=0, max_batch=16)
col = db.create("t", "c", base.shape[1], [], normalize=True)
for lo in range(0, n, 20_000):
    col.upsert(list(range(lo, lo + 20_000)), np.asarray(base[lo:lo + 20_000], np.float32))
col.search(queries[0], 10)
out = {}
for th in (8, 12, 16, 24, 32):
    for rnd in range(3):
        for cap in (8, 16):
            col.combiner.limit = 16
            col.combiner._size = (lambda q: min(8, q)) if cap == 8 else type(col.combiner)._size.__get__(col.combiner)
            r = run(col, lambda q: col.search(q, 10), queries, th, 3.0)
            out.setdefault(f"{th} luồng, {'cố định 8' if cap == 8 else 'tự chọn'}", []).append(r["qps"])
    print(th, {c: v for c, v in out.items() if c.startswith(f"{th} ")}, flush=True)
(HERE / "results_batch_cap.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
