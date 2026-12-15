"""Nạp ảnh chụp: CRC32 song song phải bằng zlib.crc32; ảnh chụp cụt/hỏng bị từ chối và dựng lại từ SQLite.

Chạy: python -m unittest discover -s tests -p "test_snapshot_load.py"   (trong H:/SynVec)
"""
import random
import shutil
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from synvec import Database  # noqa: E402
from synvec import collection as C  # noqa: E402


class Crc(unittest.TestCase):
    def test_parallel_equals_zlib(self):
        rnd = random.Random(7)
        old = C.CRC_BLOCK
        C.CRC_BLOCK = 1000
        try:
            for n in (0, 1, 1999, 2000, 2001, 12345, 99999):
                data = bytes(rnd.getrandbits(8) for _ in range(n))
                with memoryview(data) as v:
                    self.assertEqual(C.crc32_of(v, workers=4), zlib.crc32(data), n)
        finally:
            C.CRC_BLOCK = old


class Damaged(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="synvec_snapload_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_truncated_and_short_files_fall_back(self):
        rng = np.random.default_rng(1)
        db = Database(self.tmp, gpu=None, snapshot_every_s=0)
        col = db.create("t", "c", 16, ["g"], scale=3.0)
        col.upsert(list(range(200)), rng.standard_normal((200, 16)).astype(np.float32), [{"g": i % 3} for i in range(200)])
        col.snapshot()
        db.close()
        snap = self.tmp / "t" / "c" / "snapshot.bin"
        good = snap.read_bytes()
        for cut in (0, 5, 12, len(good) // 2, len(good) - 1):
            snap.write_bytes(good[:cut])
            db = Database(self.tmp, gpu=None, snapshot_every_s=0)
            col = db.get("t", "c")
            self.assertEqual(col.recovery["method"], "rebuild", cut)
            self.assertEqual(len(col.where), 200, cut)
            db.close()
        snap.write_bytes(good)
        db = Database(self.tmp, gpu=None, snapshot_every_s=0)
        self.assertEqual(db.get("t", "c").recovery["method"], "snapshot")
        db.close()


if __name__ == "__main__":
    unittest.main()
