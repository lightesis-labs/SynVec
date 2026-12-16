"""Các lần upsert đến cùng lúc ghi chung một giao dịch: ít lần fsync hơn, còn kết quả và lỗi như ghi lần lượt."""
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from synvec import BadRequest, Database  # noqa: E402
from synvec import collection as C  # noqa: E402

DIM = 16
WAIT = 30


class TestGroupCommit(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="synvec_group_"))
        self.db = Database(self.tmp, gpu=None, snapshot_every_s=0, result_cache=0)
        self.col = self.db.create("t", "c", DIM, ["g", {"name": "lang", "type": "text"}], scale=3.0)
        self.v = np.random.default_rng(3).standard_normal((400, DIM)).astype(np.float32)
        self.calls = []                                 # id của từng giao dịch ghi
        real = self.col.store.write

        def write(upserts, deletes, labels=()):
            out = real(upserts, deletes, labels)
            self.calls.append([r[0] for r in upserts])
            return out
        self.col.store.write = write

    def tearDown(self):
        self.db.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def together(self, *calls):
        """Cho các lời gọi upsert vào hàng theo đúng thứ tự trong lúc wlock bị giữ, rồi thả: chúng gặp nhau ở hàng chờ.
        Trả kết quả hoặc lỗi của từng lời gọi."""
        out = [None] * len(calls)

        def run(n, kw):
            try:
                out[n] = self.col.upsert(**kw)
            except Exception as e:                  # noqa: BLE001
                out[n] = e

        threads = []
        with self.col.wlock:
            for n, kw in enumerate(calls):
                t = threading.Thread(target=run, args=(n, kw))
                t.start()
                threads.append(t)
                deadline = time.monotonic() + WAIT
                while len(self.col.queue) <= n:
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.001)
        for t in threads:
            t.join(WAIT)
            self.assertFalse(t.is_alive())
        self.assertFalse(self.col.queue)
        self.assertFalse(self.col.leading)
        return out

    def one(self, rid, lang="vi", **kw):
        return dict(ids=[rid], vecs=self.v[rid:rid + 1], cols=[{"g": rid, "lang": lang}], **kw)

    def test_waiting_calls_share_one_transaction(self):
        out = self.together(*[self.one(i) for i in range(12)])
        self.assertEqual(self.calls, [list(range(12))])
        self.assertEqual(out, [dict(written=1, seq=i + 1) for i in range(12)])
        self.assertEqual(sorted(self.col.where), list(range(12)))

    def test_same_id_splits_the_group_and_last_call_wins(self):
        a = self.one(5)
        b = dict(ids=[5], vecs=self.v[9:10], cols=[{"g": 77, "lang": "vi"}])
        out = self.together(self.one(1), a, b, self.one(2))
        self.assertEqual(self.calls, [[1, 5], [5, 2]])
        self.assertEqual([r["seq"] for r in out], [1, 2, 3, 4])
        s, p = self.col.where[5]
        np.testing.assert_array_equal(self.col.segments[s].vec[p], self.v[9])
        self.assertEqual(self.col.segments[s].cols[1, p], 77)

    def test_bad_columns_fail_only_their_own_call(self):
        bad = dict(ids=[3], vecs=self.v[3:4], cols=[{"nope": 1}])
        out = self.together(self.one(1), bad, self.one(2))
        self.assertIsInstance(out[1], BadRequest)
        self.assertEqual([out[0]["seq"], out[2]["seq"]], [1, 2])
        self.assertEqual(sorted(self.col.where), [1, 2])

    def test_new_labels_are_shared_inside_a_group(self):
        self.together(self.one(1, "en"), self.one(2, "fr"), self.one(3, "en"))
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(sorted(n for _, n in self.col.store.labels()), ["en", "fr"])
        ids = {name: i for i, name in self.col.store.labels()}
        got = {rid: int(self.col.segments[s].cols[2, p]) for rid, (s, p) in self.col.where.items()}
        self.assertEqual(got, {1: ids["en"], 2: ids["fr"], 3: ids["en"]})

    def test_store_failure_from_one_call_does_not_fail_the_others(self):
        inner = self.col.store.write

        def write(upserts, deletes, labels=()):
            if any(r[0] == 2 for r in upserts):
                raise OSError("hàng 2 không ghi được")
            return inner(upserts, deletes, labels)
        self.col.store.write = write
        out = self.together(self.one(1, "en"), self.one(2, "de"), self.one(3, "fr"))
        self.assertIsInstance(out[1], OSError)
        self.assertEqual([out[0]["seq"], out[2]["seq"]], [1, 2])
        self.assertEqual(sorted(self.col.where), [1, 3])
        self.assertEqual(sorted(n for _, n in self.col.store.labels()), ["en", "fr"])

    def test_group_is_capped(self):
        with mock.patch.object(C, "MAX_GROUP_ROWS", 4):
            self.together(*[self.one(i) for i in range(10)])
        self.assertEqual(self.calls, [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]])

    def test_first_call_fixes_the_scale_alone(self):
        col = self.db.create("t", "fresh", DIM)
        self.col, calls = col, []
        real = col.store.write

        def write(upserts, deletes, labels=()):
            calls.append([r[0] for r in upserts])
            return real(upserts, deletes, labels)
        col.store.write = write
        self.together(*[dict(ids=[i], vecs=self.v[i:i + 1]) for i in range(5)])
        self.assertEqual(calls, [[0], [1, 2, 3, 4]])
        self.assertAlmostEqual(col.scale, float(np.quantile(np.abs(self.v[:1]), 0.999)), places=6)

    def test_closed_collection_rejects_every_waiting_call(self):
        self.col.closed = True
        out = self.together(self.one(1), self.one(2))
        self.col.closed = False
        self.assertTrue(all(isinstance(e, BadRequest) for e in out), out)

    def test_concurrent_writers_end_in_the_same_state_as_the_store(self):
        errors = []

        def work(t):
            try:
                for n in range(150):
                    rid = (t * 37 + n) % 120                # nhiều luồng ghi đè cùng id
                    r = self.col.upsert([rid], self.v[t * 40 + n % 40:][:1], [{"g": t, "lang": f"l{t}"}])
                    self.assertGreater(r["seq"], 0)
            except Exception as e:                  # noqa: BLE001
                errors.append(e)

        threads = [threading.Thread(target=work, args=(t,)) for t in range(8)]
        [t.start() for t in threads]
        [t.join(120) for t in threads]
        self.assertEqual(errors, [])
        self.assertEqual(self.col.store.seq, 8 * 150)
        rows = self.col.store.changes(0, 10000)
        self.assertEqual({r[0] for r in rows}, set(self.col.where))
        for rid, _, _, vec, cols, _ in rows:
            s, p = self.col.where[rid]
            seg = self.col.segments[s]
            self.assertEqual(bytes(np.asarray(seg.vec[p]).tobytes()), vec)
            self.assertEqual(seg.cols[1:, p].astype("<i4").tobytes(), cols)


if __name__ == "__main__":
    unittest.main()
