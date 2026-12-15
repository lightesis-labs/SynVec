"""Cột chữ / cột tags, bộ lọc in / not / $or / $and / $not, và thời hạn (ttl).

Điều bắt buộc: card, chép tạm, CPU cho kết quả giống hệt nhau và đúng như tests/oracle.py, qua ghi đè, xoá, dọn,
ảnh chụp, mở lại, sao lưu - khôi phục, bản sao.
"""
import json
import threading
import unittest
from unittest import mock

import numpy as np

from test_core import DIM, MODES, SCALE, Base, BadRequest, clustered
from oracle import Oracle
from synvec.collection import Collection

COLUMNS = ["g", {"name": "lang", "type": "text"}, {"name": "tags", "type": "tags", "max": 3}]
LANGS = ["vi", "en", "fr", None]
TAGS = ["a", "b", "c", "d", "e"]


def rows(rng, n):
    out = []
    for _ in range(n):
        row = {"g": int(rng.integers(0, 6))}
        lang = LANGS[rng.integers(0, len(LANGS))]
        if lang is not None:
            row["lang"] = lang
        row["tags"] = [TAGS[i] for i in rng.choice(len(TAGS), rng.integers(0, 4), replace=False)]
        out.append(row)
    return out


FILTERS = [
    None,
    {"lang": "vi"},
    {"lang": {"in": ["vi", "fr"]}},
    {"lang": {"not": "vi"}},
    {"lang": {"in": []}},
    {"lang": "chưa-từng-ghi"},
    {"lang": {"not": {"in": ["chưa-từng-ghi"]}}},
    {"tags": "a"},
    {"tags": {"any": ["a", "e"]}},
    {"tags": {"all": ["a", "b"]}},
    {"tags": {"all": []}},
    {"tags": {"any": []}},
    {"tags": {"not": "c"}},
    {"g": {"in": [1, 4]}},
    {"g": {"in": []}},
    {"g": {"not": [2, 4]}},
    {"$or": [{"g": 1}, {"lang": "en"}]},
    {"$or": []},
    {"$and": []},
    {"$not": {}},
    {"$not": {"$or": [{"g": [0, 2]}, {"tags": "d"}]}},
    {"g": [0, 3], "$or": [{"tags": {"all": ["a", "c"]}}, {"$not": {"lang": "en"}}]},
    {"$and": [{"lang": "vi"}, {"tags": {"not": {"any": ["b", "c"]}}}]},
    {"g": [5, 1]},
]


def answers(col, queries, filters=FILTERS, **kw):
    return [[(h["id"], h["score"]) for h in col.search(q, 7, f, **kw)] for q in queries for f in filters]


def expected(oracle, queries, filters=FILTERS, **kw):
    return [[(i, s) for i, s, _ in oracle.search(q, 7, f, **kw)] for q in queries for f in filters]


def dataset(seed=3, n=2500):
    rng = np.random.default_rng(seed)
    return rng, clustered(rng, n), rows(rng, n), clustered(rng, 4)


class TestFilters(Base):
    def assertAnswers(self, col, oracle, queries, filters=FILTERS, **kw):
        self.assertSame(answers(col, queries, filters, **kw), expected(oracle, queries, filters, **kw))

    def test_matches_oracle_in_every_mode(self):
        rng, v, c, queries = dataset()
        over = rng.choice(2500, 300, replace=False).tolist()
        v2, c2 = clustered(rng, 300), rows(rng, 300)
        gone = rng.choice(2500, 200, replace=False).tolist()
        results = {}
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                db = self.open(name, gpu, budget)
                col = db.create("t", "c", DIM, COLUMNS, scale=SCALE)
                oracle = Oracle(COLUMNS, SCALE)
                for ids, vecs, cols in ((list(range(2500)), v, c), (over, v2, c2)):
                    col.upsert(ids, vecs, cols)
                    oracle.upsert(ids, vecs, cols)
                col.delete(gone)
                oracle.delete(gone)
                self.assertAnswers(col, oracle, queries)
                results[name] = answers(col, queries)
                many = col.search_many(queries, 7, FILTERS[-2])
                self.assertEqual([[(h["id"], h["score"]) for h in o] for o in many],
                                 [[(h["id"], h["score"]) for h in col.search(q, 7, FILTERS[-2])] for q in queries])
        self.assertTrue(all(r == results["cpu"] for r in results.values()))

    def test_hits_show_labels_and_survive_compact_reopen_restore(self):
        _, v, c, queries = dataset(n=1500)
        name, gpu, budget = MODES[-1] if len(MODES) == 1 else MODES[1]
        db = self.open(name, gpu, budget)
        col = db.create("t", "c", DIM, COLUMNS, scale=SCALE)
        oracle = Oracle(COLUMNS, SCALE)
        col.upsert(list(range(1500)), v, c)
        oracle.upsert(list(range(1500)), v, c)
        hit = col.search(v[3], 1)[0]
        self.assertEqual(hit["columns"], oracle.rows[hit["id"]][1])
        col.delete(list(range(0, 900, 2)))
        oracle.delete(list(range(0, 900, 2)))
        col.compact()
        self.assertAnswers(col, oracle, queries)
        col.snapshot()
        col.upsert([9000], v[:1], [{"lang": "de", "tags": ["mới"]}])      # nhãn mới sau ảnh chụp
        oracle.upsert([9000], v[:1], [{"lang": "de", "tags": ["mới"]}])
        db = self.reopen(db, name, gpu=gpu, budget=budget)
        col = db.get("t", "c")
        filters = FILTERS + [{"lang": "de"}, {"tags": "mới"}]
        self.assertAnswers(col, oracle, queries, filters)
        db.backup("t", "c", self.tmp / "bk")
        db.restore("t", "c2", self.tmp / "bk")
        self.assertAnswers(db.get("t", "c2"), oracle, queries, filters)

    def test_replica_gets_labels(self):
        _, v, c, queries = dataset(n=600)
        db = self.open("cpu")
        src = db.create("t", "src", DIM, COLUMNS, scale=SCALE)
        dst = db.create("t", "dst", DIM, COLUMNS, replica_of="x")
        src.upsert(list(range(600)), v, c)
        since = 0
        while True:
            changes = src.changes(since, 250)
            if not changes:
                break
            labels = json.loads(json.dumps(src.labels_of(changes)))           # qua mạng: khoá thành chuỗi
            dst.apply_changes(changes_to_rows(changes), src.scale, labels)
            since = changes[-1][1]
        self.assertEqual(answers(dst, queries), answers(src, queries))
        self.assertEqual(dst.search(v[5], 1)[0]["columns"], src.search(v[5], 1)[0]["columns"])

    def test_many_labels_written_while_searching(self):
        rng, v, _, queries = dataset(n=800)
        db = self.open("cpu")
        col = db.create("t", "c", DIM, COLUMNS, scale=SCALE)
        col.upsert(list(range(400)), v[:400], [{"lang": "vi"}] * 400)
        errors = []

        def read():
            try:
                for _ in range(100):
                    for hit in col.search(queries[0], 20, {"lang": {"not": "en"}}):
                        assert hit["columns"]["lang"] != "en" and all(hit["columns"]["tags"])
            except BaseException as e:
                errors.append(e)

        t = threading.Thread(target=read)
        t.start()
        for i in range(400, 800, 10):
            col.upsert(list(range(i, i + 10)), v[i:i + 10], [{"tags": [f"t{j}", f"u{j}"]} for j in range(i, i + 10)])
        t.join()
        self.assertEqual(errors, [])
        self.assertEqual(col.search(v[799], 1, {"tags": {"all": ["t799", "u799"]}})[0]["id"], 799)

    def test_bad_input(self):
        db = self.open("cpu")
        for columns in (["g", "g"], [{"name": "a", "type": "float"}], [{"name": "a", "type": "text", "max": 2}],
                        [{"name": "a", "type": "tags", "max": 0}], [{"name": "a", "type": "tags", "max": 32},
                        {"name": "b", "type": "tags", "max": 29}], ["_expires"], [1], {"a": 1}):
            with self.subTest(columns=columns), self.assertRaises(BadRequest):
                db.create("t", "bad", DIM, columns)
        with self.assertRaises(BadRequest):
            db.create("t", "bad", DIM, COLUMNS, partition_by="tags")
        with self.assertRaises(BadRequest):
            db.create("t", "bad", DIM, COLUMNS, ttl="yes")
        col = db.create("t", "c", DIM, COLUMNS, scale=SCALE)
        self.assertEqual(col.search(np.ones(DIM), 3, {"lang": "vi"}), [])     # bộ còn trống
        v = np.ones((1, DIM), np.float32)
        for row in ({"lang": 3}, {"g": "3"}, {"tags": "a"}, {"tags": [1]}, {"tags": ["a", "b", "c", "d"]},
                    {"lang": ""}, {"lang": "x" * 257}, {"lang": "\ud800"}, {"nope": 1}, {"g": 1.5}, {"g": True}):
            with self.subTest(row=row), self.assertRaises(BadRequest):
                col.upsert([1], v, [row])
        with self.assertRaises(BadRequest):
            col.upsert([1], v, ttl_s=5)                                       # bộ không có ttl
        self.assertEqual(col.info()["rows"], 0)
        col.upsert([1], v, [{"tags": ["a", "a", "a", "a"]}])                  # nhãn trùng được gộp
        self.assertEqual(col.search(v[0], 1)[0]["columns"], {"g": 0, "lang": None, "tags": ["a"]})
        deep = {"g": 1}
        for _ in range(20):
            deep = {"$not": deep}
        for flt in ({"lang": 3}, {"g": "a"}, {"g": {"any": [1]}}, {"lang": {"all": ["a"]}}, {"g": {"in": 3}},
                    {"g": {"in": [1], "not": 2}}, {"$or": {"g": 1}}, {"$not": [1]}, {"nope": 1}, {"g": [1, 2, 3]},
                    {"lang": ["vi"]}, deep, {"g": {"in": list(range(20_000))}}, {"$or": [{"g": 1}] * 300}, "g=1"):
            with self.subTest(flt=str(flt)[:60]), self.assertRaises(BadRequest):
                col.search(v[0], 3, flt)

    def test_partition_by_text_column(self):
        _, v, c, queries = dataset(n=1200)
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                db = self.open(name, gpu, budget)
                col = db.create("t", "c", DIM, COLUMNS, scale=SCALE, partition_by="lang")
                oracle = Oracle(COLUMNS, SCALE)
                col.upsert(list(range(1200)), v, c)
                oracle.upsert(list(range(1200)), v, c)
                self.assertAnswers(col, oracle, queries)
                before = col.info()["skipped_scans"]
                col.search(queries[0], 5, {"lang": "en"})
                self.assertGreater(col.info()["skipped_scans"], before)


def changes_to_rows(changes):
    """Dòng của changes() (vec, cols là bytes) -> dòng cho apply_changes, như bản sao qua mạng làm."""
    return [(rid, seq, deleted, None if deleted else np.frombuffer(vec, "<f4").copy(),
             None if deleted else np.frombuffer(cols, "<i4").copy(), text)
            for rid, seq, deleted, vec, cols, text in changes]


class TestTtl(Base):
    def test_expired_rows_disappear_and_are_purged(self):
        _, v, c, queries = dataset(n=900)
        clock = [1_800_000_000.0]
        with mock.patch.object(Collection, "_now", lambda self: clock[0]):
            for name, gpu, budget in MODES:
                with self.subTest(mode=name):
                    clock[0] = 1_800_000_000.0
                    db = self.open(name, gpu, budget)
                    col = db.create("t", "c", DIM, COLUMNS, scale=SCALE, ttl=True)
                    oracle = Oracle(COLUMNS, SCALE)
                    lives = [None if i % 3 == 0 else 10 if i % 3 == 1 else 100 for i in range(900)]
                    col.upsert(list(range(900)), v, c, texts=[f"văn bản {i}" for i in range(900)], ttl_s=lives)
                    oracle.upsert(list(range(900)), v, c,
                                  expires=[None if t is None else clock[0] + t for t in lives])
                    hit = col.search(v[1], 1)[0]
                    self.assertEqual(hit["expires_at"], int(clock[0]) + 10)
                    self.assertNotIn("expires_at", col.search(v[0], 1)[0])
                    for step in (0, 9, 11, 50, 101):
                        clock[0] = 1_800_000_000.0 + step
                        filters = [None, {"g": 2}, {"$or": [{"lang": "vi"}, {"tags": "b"}]}]
                        self.assertSame(answers(col, queries, filters),
                                        expected(oracle, queries, filters, now=clock[0]))
                    self.assertEqual(sorted(col.texts([0, 1, 2])), [0])
                    self.assertEqual([h["id"] for h in col.keyword_search("văn bản 1", 5, mode="all")], [])
                    self.assertEqual(col.info()["rows"], 900)
                    self.assertEqual(col.purge_expired(), 600)
                    self.assertEqual(col.info()["rows"], 300)
                    self.assertEqual(col.purge_expired(), 0)
                    col.upsert([1], v[1:2])                                   # ghi lại id đã hết hạn
                    self.assertEqual(col.search(v[1], 1)[0]["id"], 1)

    def test_bad_ttl(self):
        db = self.open("cpu")
        col = db.create("t", "c", DIM, ["g"], scale=SCALE, ttl=True)
        v = np.ones((2, DIM), np.float32)
        for ttl in (-1, 0, "5", True, float("nan"), float("inf"), [5], 2 ** 31):
            with self.subTest(ttl=ttl), self.assertRaises(BadRequest):
                col.upsert([1, 2], v, ttl_s=ttl)
        col.upsert([1, 2], v, ttl_s=2 ** 31 - 1)                              # quá năm 2093: kẹp, không tràn
        self.assertEqual(len(col.search(v[0], 5)), 2)


if __name__ == "__main__":
    unittest.main()
