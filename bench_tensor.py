"""Tensor core so với nhân dot4, và trần lượt 16 so với 32, xen kẽ (cùng lần chạy, loại nhiễu card dùng chung) trên 1 triệu vector 768 chiều.
Chạy: cd H:\\SynVec; python bench_tensor.py   -> results_tensor.json"""
import json
import shutil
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
tmp = Path(tempfile.mkdtemp(prefix="synvec_tensor_"))
db = Database(tmp / "db", gpu=0, snapshot_every_s=0, max_batch=32)
col = db.create("t", "c", base.shape[1], [], normalize=True)
for lo in range(0, n, 20_000):
    col.upsert(list(range(lo, lo + 20_000)), np.asarray(base[lo:lo + 20_000], np.float32))
print("built", flush=True); col.search(queries[0], 10); print("warm", flush=True)
mma = dict(db.kern.mma)
assert mma, "card không có tensor core (sm_80 trở lên)"
configs = {"dot4, trần 16": ({}, 16), "tensor, trần 16": (mma, 16), "tensor, trần 32": (mma, 32)}
# kết quả phải giống từng bit giữa các cách
answers = {}
for name, (kern_mma, cap) in configs.items():
    db.kern.mma = kern_mma
    col.combiner.limit = cap
    answers[name] = [[(h["id"], h["score"]) for h in col.search(q, 10)] for q in queries[:16]]
assert all(a == answers["dot4, trần 16"] for a in answers.values()), "kết quả khác nhau giữa các cách chấm"
out = {}
for th in (1, 8, 16, 24, 32):
    for rnd in range(3):
        for name, (kern_mma, cap) in configs.items():
            db.kern.mma = kern_mma
            col.combiner.limit = cap
            r = run(col, lambda q: col.search(q, 10), queries, th, 3.0)
            out.setdefault(f"{th} luồng, {name}", []).append(r["qps"])
    print(th, {c: v for c, v in out.items() if c.startswith(f"{th} ")}, flush=True)
(HERE / "results_tensor.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
db.close()
shutil.rmtree(tmp, ignore_errors=True)
