"""Tiến trình con cho bài thử sập: in "PID <số>", rồi ghi liên tục, in "ACK <id cuối> <seq>" sau mỗi lần ghi đã bền.
Tiến trình cha giết nó giữa chừng rồi mở lại để kiểm tra mọi lần ghi đã ACK đều còn."""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synvec import Database  # noqa: E402

root, gpu = sys.argv[1], None if sys.argv[2] == "cpu" else int(sys.argv[2])
print("PID", os.getpid(), flush=True)
db = Database(root, gpu=gpu, segment_rows=1024, snapshot_every_s=0)
col = db.create("t", "crash", 32, ["g"])
rng = np.random.default_rng(7)
rid = 0
for batch in range(10 ** 6):
    v = rng.standard_normal((50, 32)).astype(np.float32)
    ids = list(range(rid, rid + 50))
    col.upsert(ids, v, [{"g": i % 5} for i in ids])
    rid += 50
    if batch % 3 == 2:
        col.delete(ids[:10])
    if batch % 7 == 6:
        col.snapshot()
    print("ACK", rid - 1, col.store.seq, flush=True)
