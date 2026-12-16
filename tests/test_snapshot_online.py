"""Ảnh chụp chỉ giữ khoá chỉ mục lúc chốt trạng thái: trong khi tệp đang ghi, câu tìm và lần ghi vẫn chạy, và ảnh chụp
vẫn đúng là trạng thái ở seq đã chốt."""
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from synvec import Database  # noqa: E402
from synvec import collection as C  # noqa: E402

DIM = 16
WAIT = 30


class TestSnapshotOnline(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="synvec_online_"))
        self.dbs = []
        rng = np.random.default_rng(11)
        self.v = rng.standard_normal((1200, DIM)).astype(np.float32)
        self.q = rng.standard_normal((5, DIM)).astype(np.float32)
        self.col = self.open("live").create("t", "c", DIM, ["g"], scale=3.0)
        self.put(range(200))

    def tearDown(self):
        for db in self.dbs:
            db.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def open(self, name):
        db = Database(self.tmp / name, gpu=None, snapshot_every_s=0, segment_rows=600, result_cache=0)
        self.dbs.append(db)
        return db

    def put(self, ids, shift=0):
        ids = list(ids)
        return self.col.upsert(ids, self.v[[i + shift for i in ids]], [{"g": i % 3} for i in ids])

    def during_snapshot(self, work):
        """Chụp ảnh, dừng ngay giữa lúc ghi tệp, chạy `work` ở luồng khác (phải xong khi ảnh chụp còn dở)."""
        inside, go = threading.Event(), threading.Event()
        real, out, errors = C._crc_write, {}, []

        def slow(f, data, crc):
            if not inside.is_set():
                inside.set()
                go.wait(WAIT * 2)
            return real(f, data, crc)

        def snap():
            try:
                out["snap"] = self.col.snapshot()
            except BaseException as e:
                errors.append(e)

        def run():
            try:
                work()
            except BaseException as e:
                errors.append(e)

        with mock.patch.object(C, "_crc_write", slow):
            t = threading.Thread(target=snap)
            t.start()
            try:
                self.assertTrue(inside.wait(WAIT))
                w = threading.Thread(target=run)
                w.start()
                w.join(WAIT)
                blocked = w.is_alive()
            finally:
                go.set()
                t.join(WAIT)
            w.join(WAIT)
        self.assertFalse(blocked, "việc khác phải chờ ảnh chụp ghi xong")
        self.assertEqual(errors, [])
        return out["snap"]

    def reopened(self):
        """Mở bản chép của thư mục, như sau khi sập: ảnh chụp + phát lại phần sau nó."""
        name = f"copy{len(self.dbs)}"
        shutil.copytree(self.tmp / "live", self.tmp / name)
        col = self.open(name).get("t", "c")
        self.assertEqual(col.recovery["method"], "snapshot", col.recovery)
        return col

    def answers(self, col):
        return [col.search(q, k=20) for q in self.q]

    def test_search_runs_while_snapshot_writes(self):
        before = self.answers(self.col)
        got = []
        self.during_snapshot(lambda: got.append(self.answers(self.col)))
        self.assertEqual(got, [before])

    def test_overwrites_and_deletes_after_the_cut_are_replayed(self):
        cut = self.col.info()["seq"]

        def work():
            self.put(range(0, 40), shift=300)
            self.col.delete(list(range(40, 60)))
        snap = self.during_snapshot(work)
        self.assertEqual(snap["seq"], cut)
        self.assertGreater(self.col.info()["seq"], cut)
        self.assertEqual(self.answers(self.reopened()), self.answers(self.col))

    def test_segment_grows_and_new_segment_opens_while_snapshot_writes(self):
        cap = self.col.segments[0].cap
        self.during_snapshot(lambda: self.put(range(200, 1100)))
        self.assertGreater(self.col.segments[0].cap, cap)
        self.assertGreater(len(self.col.segments), 1)
        self.assertEqual(self.answers(self.reopened()), self.answers(self.col))


if __name__ == "__main__":
    unittest.main()
