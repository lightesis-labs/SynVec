"""Bộ nhớ đệm kết quả: câu hỏi lặp trả y hệt lần trước; mọi thay đổi dữ liệu hay cấu hình làm nó bỏ đi."""
import copy
import shutil
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from synvec import BadRequest, Database
from synvec.cache import ResultCache

PROGRAM = '''
def score(sim: f32, g: i32, w: f32) -> f32:
    return sim + w * f32(g)
'''


class TestResultCache(unittest.TestCase):
    def test_hit_requires_same_version_and_returns_copies(self):
        c = ResultCache(4)
        c.put("a", 1, 1, [{"id": 1}])
        got = c.get("a", 1)
        self.assertEqual(got, [{"id": 1}])
        got[0]["id"] = 99                               # sửa bản nhận được không làm hỏng bản đã cất
        self.assertEqual(c.get("a", 1), [{"id": 1}])
        self.assertIsNone(c.get("a", 2))                # phiên bản khác: không trả

    def test_put_skipped_when_version_moved_on(self):
        c = ResultCache(4)
        c.put("a", 1, 2, [1])                           # tính ở phiên bản 1 nhưng bây giờ đã 2
        self.assertIsNone(c.get("a", 1))
        self.assertIsNone(c.get("a", 2))

    def test_least_recently_used_is_dropped(self):
        c = ResultCache(2)
        for key in "abc":
            c.put(key, 0, 0, [key])
        self.assertIsNone(c.get("a", 0))
        self.assertEqual(c.get("b", 0), ["b"])


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="synvec_cache_"))
        self.dbs = []
        self.rng = np.random.default_rng(5)

    def tearDown(self):
        for db in self.dbs:
            db.close()
        shutil.rmtree(self.tmp)

    def open(self, **kw):
        db = Database(self.tmp / f"db{len(self.dbs)}", gpu=None, snapshot_every_s=0, segment_rows=600, **kw)
        self.dbs.append(db)
        return db

    def vectors(self, n):
        return self.rng.standard_normal((n, 16)).astype(np.float32)


class TestCollectionCache(Base):
    def make(self, **kw):
        col = self.open(**kw).create("t", "c", 16, ["g"], scale=1.0)
        self.v = self.vectors(300)
        col.upsert(np.arange(300), self.v, [{"g": i % 5} for i in range(300)])
        return col

    def test_repeat_hits_and_equals_uncached(self):
        col = self.make()
        q = self.v[7]
        first = col.search(q, 10)
        self.assertEqual(col.info()["result_cache"]["hits"], 0)
        again = col.search(q, 10)
        self.assertEqual(again, first)
        self.assertEqual(col.info()["result_cache"]["hits"], 1)
        off = self.make_off()
        self.assertEqual(off.search(q, 10), first)

    def make_off(self):
        col = self.open(result_cache=0).create("t", "c", 16, ["g"], scale=1.0)
        col.upsert(np.arange(300), self.v, [{"g": i % 5} for i in range(300)])
        return col

    def test_off_never_counts(self):
        col = self.make_off_only()
        col.search(self.v[1], 5)
        col.search(self.v[1], 5)
        self.assertEqual(col.info()["result_cache"], dict(entries=0, hits=0, misses=0))

    def make_off_only(self):
        self.v = self.vectors(300)
        return self.make_off()

    def test_returned_result_can_be_mutated(self):
        col = self.make()
        got = col.search(self.v[3], 5)
        want = copy.deepcopy(got)
        got[0]["id"] = -1
        got.clear()
        self.assertEqual(col.search(self.v[3], 5), want)

    def test_every_change_invalidates(self):
        col = self.make()
        q = self.v[11]

        def fresh():
            col.search(q, 10)
            before = col.info()["result_cache"]["hits"]
            col.search(q, 10)
            self.assertEqual(col.info()["result_cache"]["hits"], before + 1)         # lần lặp trúng đệm

        fresh()
        changes = [
            lambda: col.upsert([11], q[None] * 0 + 5, [{"g": 1}]),          # ghi đè hàng
            lambda: col.upsert([1000], q[None], [{"g": 2}]),                # hàng mới giống hệt câu hỏi
            lambda: col.delete([1000]),
            lambda: col.set_program("p", PROGRAM),
            lambda: col.build_clusters(4),
            lambda: col.compact(),
        ]
        for change in changes:
            change()
            hits = col.info()["result_cache"]["hits"]
            after = col.search(q, 10)
            self.assertEqual(col.info()["result_cache"]["hits"], hits, "sau thay đổi phải tính lại")
            self.assertEqual(after, col.search(q, 10))
            fresh()

    def test_answers_follow_writes(self):
        col = self.make()
        q = self.v[20]
        self.assertEqual(col.search(q, 1)[0]["id"], 20)
        col.search(q, 1)                                # đã đệm
        col.delete([20])
        self.assertNotEqual(col.search(q, 1)[0]["id"], 20)
        col.upsert([5000], q[None], [{"g": 0}])
        self.assertEqual(col.search(q, 1)[0]["id"], 5000)

    def test_options_are_part_of_the_key(self):
        col = self.make()
        q = self.v[2]
        col.set_program("p", PROGRAM)
        variants = [dict(k=5), dict(k=6), dict(k=5, flt={"g": 1}), dict(k=5, flt={"g": 2}), dict(k=5, refine=False),
                    dict(k=5, exclude_ids={2}), dict(k=5, exclude_ids={2, 3}), dict(k=5, min_score=0.2),
                    dict(k=5, program="p", args={"w": 0.0}), dict(k=5, program="p", args={"w": 5.0})]
        seen = []
        for kw in variants:
            seen.append(col.search(q, **kw))
        for kw, want in zip(variants, seen):
            self.assertEqual(col.search(q, **kw), want, kw)
        self.assertEqual(col.info()["result_cache"]["hits"], len(variants))
        self.assertNotEqual(seen[8], seen[9])

    def test_search_many_mixes_hits_and_misses(self):
        col = self.make()
        qs = self.v[:6]
        col.search(qs[1], 5)
        col.search(qs[4], 5)
        got = col.search_many(qs, 5)
        self.assertEqual(col.info()["result_cache"]["hits"], 2)
        self.assertEqual(got, [col.search(q, 5) for q in qs])

    def test_ttl_collection_is_not_cached(self):
        col = self.open().create("t", "ttl", 16, ["g"], scale=1.0, ttl=True)
        col.upsert([1, 2, 3], self.vectors(3), [{"g": 0}] * 3, ttl_s=[3600, 3600, 3600])
        col.search(self.vectors(1)[0], 3)
        q = self.vectors(1)[0]
        col.search(q, 3)
        col.search(q, 3)
        self.assertEqual(col.info()["result_cache"]["hits"], 0)

    def test_bad_option_rejected(self):
        for bad in (-1, 1.5, "8", True):
            with self.assertRaises(BadRequest):
                Database(self.tmp / "bad", gpu=None, snapshot_every_s=0, result_cache=bad)

    def test_concurrent_writes_never_serve_stale(self):
        col = self.make()
        q = self.v[0]
        stop, errors = threading.Event(), []

        def writer():
            n = 0
            while not stop.is_set():
                n += 1
                col.upsert([9000], q[None] * (1 + n % 3), [{"g": n % 5}])
                got = col.search(q, 1)                  # ngay sau khi ghi xong phải thấy hàng đó hoặc hàng cùng điểm
                if not got or got[0]["id"] not in (0, 9000):
                    errors.append(got)

        def reader():
            while not stop.is_set():
                col.search(q, 3)

        threads = [threading.Thread(target=writer)] + [threading.Thread(target=reader) for _ in range(3)]
        [t.start() for t in threads]
        threading.Event().wait(1.5)
        stop.set()
        [t.join(20) for t in threads]
        self.assertFalse(errors)
        for n in range(3):                              # trạng thái cuối: đệm và không đệm phải cho cùng kết quả
            col.upsert([9000], q[None] * (n + 1), [{"g": n}])
            cached = col.search(q, 5)
            col.cache.entries = 0
            try:
                self.assertEqual(col.search(q, 5), cached)
            finally:
                col.cache.entries = 4096


if __name__ == "__main__":
    unittest.main()
