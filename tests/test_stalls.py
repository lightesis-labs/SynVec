"""Những việc nặng không được làm khi đang giữ khoá chỉ mục (câu tìm sẽ phải chờ), và đường ghi nhanh cho cùng kết quả."""
import os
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
from synvec import kernels as K  # noqa: E402

DIM = 16
ROWS = 5000


def card():
    try:
        from synbit.cuda import Gpu
        Gpu()
        return "cuda"
    except Exception:
        return None


GPU = card()


class Base(unittest.TestCase):
    gpu = None

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="synvec_stalls_"))
        rng = np.random.default_rng(5)
        self.v = rng.standard_normal((ROWS, DIM)).astype(np.float32)
        self.q = rng.standard_normal((6, DIM)).astype(np.float32)
        kw = {} if self.gpu else dict(gpu=None)
        self.db = Database(self.tmp, snapshot_every_s=0, segment_rows=8192, result_cache=0, **kw)
        self.col = self.db.create("t", "c", DIM, scale=3.0)

    def tearDown(self):
        self.db.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def answers(self):
        return [self.col.search(q, k=20) for q in self.q]

    def held(self):
        """Luồng khác có lấy được khoá chỉ mục ngay lúc này không (True: đang có người giữ)."""
        got = []

        def probe():
            ok = self.col.lock.acquire(timeout=0.2)
            if ok:
                self.col.lock.release()
            got.append(not ok)
        t = threading.Thread(target=probe)
        t.start()
        t.join()
        return got[0]


class TestStalls(Base):
    def test_large_batch_is_packed_before_the_index_lock(self):
        seen = []
        real = K.pack_rows

        def spy(*a):
            seen.append(self.held())
            return real(*a)
        with mock.patch.object(K, "pack_rows", spy):
            self.col.upsert(range(ROWS), self.v)
        self.assertEqual(seen, [False])

    def test_packing_ahead_gives_the_same_index(self):
        self.col.upsert(range(ROWS), self.v)
        other = self.db.create("t", "d", DIM, scale=3.0)
        with mock.patch.object(C, "PACK_AHEAD_ROWS", 10 ** 9):
            other.upsert(range(ROWS), self.v)
        for a, b in zip(self.col.segments, other.segments, strict=True):
            self.assertTrue(np.array_equal(a.codes, b.codes))
            self.assertTrue(np.array_equal(a.cols, b.cols))
            self.assertTrue(np.array_equal(a.ids, b.ids))
            self.assertTrue(np.array_equal(a.vec[:a.used], b.vec[:b.used]))

    def test_packing_failure_after_the_commit_heals(self):
        real, calls = K.pack_rows, []

        def flaky(*a):
            calls.append(1)
            if len(calls) <= 2:
                raise MemoryError("hết RAM")
            return real(*a)
        with mock.patch.object(K, "pack_rows", flaky):
            with self.assertRaises(MemoryError):
                self.col.upsert(range(ROWS), self.v)
        self.assertIsNotNone(self.col.info()["stale"])
        self.col.search(self.q[0], 3)
        self.assertEqual(self.col.info()["rows"], ROWS)

    def test_compaction_drops_old_segments_outside_the_index_lock(self):
        self.col.upsert(range(ROWS), self.v)
        self.col.delete(range(0, ROWS, 2))
        before = self.answers()
        seen = []
        real = C.Segment.discard

        def spy(seg):
            seen.append(self.held())
            real(seg)
        with mock.patch.object(C.Segment, "discard", spy):
            self.col.compact()
        self.assertTrue(seen)
        self.assertNotIn(True, seen)
        self.assertEqual(self.answers(), before)

    def test_growing_does_not_flush(self):
        self.col.upsert(range(200), self.v[:200])
        cap = self.col.segments[0].cap
        with mock.patch.object(C, "_flush_view", side_effect=AssertionError("flush khi nới")):
            self.col.upsert(range(200, 3000), self.v[200:3000])
        self.assertGreater(self.col.segments[0].cap, cap)

    @unittest.skipUnless(os.name == "nt", "chỉ Windows đổi sang lời gọi nhả GIL")
    def test_flush_does_not_use_the_call_that_holds_the_gil(self):
        self.col.upsert(range(300), self.v[:300])
        calls = []
        real = C._kernel32

        class Spy:
            def FlushViewOfFile(self, addr, size):
                calls.append(size)
                return real.FlushViewOfFile(addr, size)
        with mock.patch.object(C, "_kernel32", Spy()):
            self.col.snapshot()
        self.assertTrue(calls)


class TestTextIndexShortcut(Base):
    def test_text_added_replaced_and_cleared(self):
        find = lambda w: [i for i, _ in self.col.store.keyword_ids([w], "any", 10)]  # noqa: E731
        if not self.col.store.has_fts:
            self.skipTest("SQLite này không có FTS5")
        self.col.upsert([1, 2], self.v[:2])
        self.col.upsert([3, 4, 5], self.v[2:5], texts=[None, "quả cam", None])
        self.assertEqual(find("cam"), [4])
        self.col.upsert([4, 6], self.v[5:7], texts=[None, "quả táo"])
        self.assertEqual(find("cam"), [])
        self.assertEqual(find("táo"), [6])
        self.col.delete([6])
        self.assertEqual(find("táo"), [])


@unittest.skipIf(GPU is None, "cần card")
class TestGrowOnCard(Base):
    gpu = GPU

    def check_against_reupload(self):
        fast = self.answers()
        seg = self.col.segments[0]
        with self.col.lock:
            self.db.unplace(seg)
            self.db.place(seg)
        self.assertEqual(self.answers(), fast)

    def test_growth_keeps_rows_on_the_card(self):
        self.col.upsert(range(200), self.v[:200])
        cap = self.col.segments[0].cap
        self.assertIsNotNone(self.col.segments[0].d_vec)
        with mock.patch.object(self.db, "place", side_effect=AssertionError("chép lại cả đoạn từ máy")):
            self.col.upsert(range(200, 3000), self.v[200:3000])
            self.col.delete(range(0, 3000, 7))
            self.col.upsert(range(3000, ROWS), self.v[3000:])
        self.assertGreater(self.col.segments[0].cap, cap)
        self.assertEqual(len(self.col.segments), 1)
        seg = self.col.segments[0]
        self.assertIsNotNone(seg.d_vec)
        self.assertEqual(self.db.gpu_used, seg.placed_bytes + 4 * seg.cap * seg.dim)
        self.check_against_reupload()

    def test_growth_without_room_for_both_copies_falls_back(self):
        self.col.upsert(range(200), self.v[:200])
        with mock.patch.object(self.db, "_grow_on_card", return_value=False):
            self.col.upsert(range(200, ROWS), self.v[200:])
        self.check_against_reupload()


if __name__ == "__main__":
    unittest.main()
