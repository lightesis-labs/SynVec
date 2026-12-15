"""Tuỳ chọn khi hỏi (exclude_ids, min_score, group_by, diversity) và ghi có điều kiện (add_if_new).

Đúng như bản tính độc lập (tests/oracle.py) và giống hệt ở card / chép tạm / CPU.
"""
import threading
import unittest

import numpy as np

from test_core import DIM, MODES, SCALE, Base, BadRequest, clustered
from test_filters import COLUMNS, rows
from oracle import Oracle


def data(n=2500, seed=11):
    rng = np.random.default_rng(seed)
    v = clustered(rng, n)
    v[1000:1100] = v[7]                       # một trăm bản sao y hệt: thử gộp nhóm, đa dạng hoá, hoà điểm
    return v, rows(rng, n), np.concatenate((clustered(rng, 3), v[7:8]))


OPTIONS = [
    dict(exclude_ids=[]),
    dict(exclude_ids=list(range(0, 2500, 2))),
    dict(exclude_ids=[7, 7, 10 ** 12] + list(range(1000, 1100))),
    dict(exclude_ids=list(range(2500))),
    dict(min_score=-1e30),
    dict(min_score=20.0),
    dict(min_score=1e30),
    dict(group_by="g"),
    dict(group_by="lang"),
    dict(diversity=0.0),
    dict(diversity=0.3),
    dict(diversity=1.0),
    dict(diversity=0.5, group_by="g", min_score=1.0, exclude_ids=[7]),
]
FILTERS = [None, {"lang": "en"}, {"g": 2}]


def answers(col, queries, ks=(1, 6, 60)):
    return [[(h["id"], h["score"]) for h in col.search(q, k, f, r, **kw)]
            for q in queries for f in FILTERS for k in ks for r in (True, False) for kw in OPTIONS]


def expected(oracle, queries, ks=(1, 6, 60)):
    return [[(i, s) for i, s, _ in oracle.search(q, k, f, r, **kw)]
            for q in queries for f in FILTERS for k in ks for r in (True, False) for kw in OPTIONS]


class TestOptions(Base):
    def test_matches_oracle_in_every_mode(self):
        v, c, queries = data()
        queries = queries[2:]
        oracle = Oracle(COLUMNS, SCALE)
        oracle.upsert(list(range(2500)), v, c)
        want = expected(oracle, queries)
        results = {}
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                db = self.open(name, gpu, budget)
                col = db.create("t", "c", DIM, COLUMNS, scale=SCALE)
                col.upsert(list(range(2500)), v, c)
                results[name] = answers(col, queries)
                self.assertSame(results[name], want)
        self.assertTrue(all(r == results["cpu"] for r in results.values()))

    def test_keyword_and_hybrid_respect_filters_and_exclude(self):
        v, c, _ = data(n=300)
        db = self.open("cpu")
        col = db.create("t", "c", DIM, COLUMNS, scale=SCALE)
        col.upsert(list(range(300)), v[:300], c, texts=["cà phê sữa" if i % 2 else "cà phê đen" for i in range(300)])
        flt = {"lang": {"in": ["vi", "en"]}, "$not": {"g": 0}}
        oracle = Oracle(COLUMNS, SCALE)
        oracle.upsert(list(range(300)), v[:300], c)
        allowed = {i for i, _, _ in oracle.search(v[0], 300, flt)}
        hits = col.keyword_search("phê sữa", 1000, flt, mode="all", exclude_ids=[1, 3])
        self.assertEqual({h["id"] for h in hits}, {i for i in allowed if i % 2} - {1, 3})
        both = col.hybrid_search(v[0], "sữa", 20, flt, exclude_ids=[h["id"] for h in col.search(v[0], 3, flt)])
        self.assertTrue(both and {h["id"] for h in both} <= allowed)
        self.assertFalse({h["id"] for h in col.search(v[0], 3, flt)} & {h["id"] for h in both})

    def test_bad_input(self):
        db = self.open("cpu")
        col = db.create("t", "c", DIM, COLUMNS, scale=SCALE)
        v = np.ones((1, DIM), np.float32)
        col.upsert([1], v)
        for kw in (dict(min_score="1"), dict(min_score=float("nan")), dict(min_score=True), dict(diversity=-0.1),
                   dict(diversity=1.1), dict(diversity="x"), dict(group_by="tags"), dict(group_by="nope"),
                   dict(group_by=1), dict(exclude_ids=1), dict(exclude_ids=["a"]), dict(exclude_ids=[1.5]),
                   dict(exclude_ids=range(100_001))):
            with self.subTest(kw=str(kw)[:60]), self.assertRaises(BadRequest):
                col.search(v[0], 3, **kw)
        self.assertEqual(col.search(v[0], 0, group_by="g"), [])
        self.assertEqual(col.search_many([], 3, group_by="g"), [])


class TestAddIfNew(Base):
    def test_like_writing_one_by_one(self):
        rng = np.random.default_rng(2)
        base = clustered(rng, 400)
        results = {}
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                db = self.open(name, gpu, budget)
                col = db.create("t", "c", DIM, ["user", {"name": "kind", "type": "text"}], normalize=True, ttl=True)
                first = col.add_if_new([1, 2, 3], base[[0, 0, 1]], 0.99, [{"user": 1}] * 3)        # bộ còn trống
                self.assertEqual((first["added"], first["duplicates"]), ([1, 3], {2: 1}))
                col.upsert(list(range(10, 210)), base[:200], [{"user": i % 4} for i in range(200)])
                batch = np.concatenate((base[150:160], base[300:310], base[300:305] * 2.0, base[0:5]))
                cols = [{"user": i % 4, "kind": "a"} for i in range(len(batch))]
                ids = list(range(1000, 1000 + len(batch)))
                ids[-1] = 10                                                       # id đã có
                steps = db.create("t", "step", DIM, ["user", {"name": "kind", "type": "text"}], normalize=True,
                                  ttl=True, scale=col.scale)
                steps.upsert([1, 3], base[[0, 1]], [{"user": 1}] * 2)
                steps.upsert(list(range(10, 210)), base[:200], [{"user": i % 4} for i in range(200)])
                added, dup = [], {}
                for rid, vec, row in zip(ids, batch, cols):
                    one = steps.add_if_new([rid], vec[None], 0.99, [row], same=["user"])
                    added += one["added"]
                    dup.update(one["duplicates"])
                got = col.add_if_new(ids, batch, 0.99, cols, same=["user"])
                self.assertEqual((got["added"], got["duplicates"]), (added, dup))
                self.assertIn(10, dup)
                self.assertGreater(len(added), 5)
                results[name] = (added, dup)
        self.assertTrue(all(r == results["cpu"] for r in results.values()))

    def test_scope_by_filter_and_expiry(self):
        db = self.open("cpu")
        col = db.create("t", "c", DIM, [{"name": "kind", "type": "text"}], normalize=True, ttl=True)
        v = clustered(np.random.default_rng(3), 1)
        col.upsert([1], v, [{"kind": "a"}])
        self.assertEqual(col.add_if_new([2], v, 0.99, [{"kind": "b"}], flt={"kind": "b"})["added"], [2])
        self.assertEqual(col.add_if_new([3], v, 0.99, flt={"kind": "a"})["duplicates"], {3: 1})
        col.delete([1, 2])
        col.upsert([4], v, ttl_s=1)
        col._now = lambda: __import__("time").time() + 10                        # hàng 4 đã hết hạn
        self.assertEqual(col.add_if_new([4], v, 0.99)["added"], [4])
        self.assertEqual(col.add_if_new([], np.empty((0, DIM)), 0.99)["added"], [])
        for call in (lambda: col.add_if_new([5, 5], np.repeat(v, 2, 0), 0.9), lambda: col.add_if_new([5], v, None),
                     lambda: col.add_if_new([5], v, "0.9"), lambda: col.add_if_new([5], v, 0.9, same="kind"),
                     lambda: col.add_if_new([5], v, 0.9, same=["nope"]), lambda: col.add_if_new([5, 6], v, 0.9)):
            with self.assertRaises(BadRequest):
                call()

    def test_two_writers_same_vector(self):
        name, gpu, budget = MODES[min(1, len(MODES) - 1)]
        db = self.open(name, gpu, budget)
        col = db.create("t", "c", DIM, [], normalize=True)
        vectors = clustered(np.random.default_rng(4), 30, centers=30)
        added, errors = [], []

        def writer(base):
            try:
                for i, v in enumerate(vectors):
                    added.extend(col.add_if_new([base + i], v[None], 0.999)["added"])
            except BaseException as e:
                errors.append(e)

        threads = [threading.Thread(target=writer, args=(b * 1000,)) for b in range(1, 5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual((errors, len(added), col.info()["rows"]), ([], 30, 30))


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(len(MODES) == 1, "cần card")
class TestKeepWarm(Base):
    def test_pings_only_while_queries_are_recent(self):
        import time
        from synvec import Database
        db = Database(self.tmp / "w", gpu=MODES[1][1], snapshot_every_s=0, keep_warm_ms=2, keep_warm_idle_s=0.4)
        self.dbs.append(db)
        col = db.create("t", "c", DIM, ["g"], scale=SCALE)
        v = clustered(np.random.default_rng(1), 300)
        col.upsert(list(range(300)), v)
        calls = [0]
        real = db.kern.scores

        def counted(*a, **k):
            calls[0] += 1
            return real(*a, **k)

        db.kern.scores = counted
        time.sleep(0.6)
        self.assertEqual(calls[0], 0)                    # chưa ai hỏi: card nghỉ
        col.search(v[0], 3)
        base = calls[0]
        time.sleep(0.25)
        self.assertGreater(calls[0], base + 5)           # còn trong cửa sổ: gọi đều
        time.sleep(0.6)
        quiet = calls[0]
        time.sleep(0.3)
        self.assertEqual(calls[0], quiet)                # hết cửa sổ: dừng
