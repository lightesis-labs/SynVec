"""Tìm từ khoá và tìm lai: đúng thứ hạng, bỏ dấu/hoa thường, ghi đè/xoá, bộ lọc cột, đầu vào lạ (toán tử FTS5, rỗng),
tệp cũ chưa có chỉ mục chữ, bản sao, đồng thời với ghi, và qua mạng."""
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from synvec import BadRequest, Database, Unavailable  # noqa: E402
from synvec.client import Client, SynVecError  # noqa: E402
from synvec.keyword import RRF_C, fuse  # noqa: E402
from synvec.store import Store  # noqa: E402
from test_server import KEYS, Server, tenants  # noqa: E402

GPU = None if os.environ.get("SYNVEC_TEST_GPU", "0") == "none" else int(os.environ.get("SYNVEC_TEST_GPU", "0"))
DIM = 8

DOCS = {
    1: "Hà Nội mùa thu rất đẹp",
    2: "Phố cổ Hà Nội và ẩm thực đường phố",
    3: "Biển Đà Nẵng mùa hè",
    4: "Straße und Café in Wien",
    5: "mùa thu mùa thu mùa thu",
}


def unit_vectors(n, seed=1):
    v = np.random.default_rng(seed).standard_normal((n, DIM)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="synvec_kw_"))
        self.db = Database(str(self.tmp / "db"), gpu=GPU, snapshot_every_s=0)
        self.col = self.db.create("t", "c", DIM, columns=["nam"])
        self.vecs = unit_vectors(len(DOCS))
        ids = list(DOCS)
        self.col.upsert(ids, self.vecs, [{"nam": 2000 + i} for i in ids], [DOCS[i] for i in ids])

    def tearDown(self):
        self.db.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def ids(self, hits):
        return [h["id"] for h in hits]


class TestKeyword(Base):
    def test_matches_and_ranking(self):
        hits = self.col.keyword_search("mùa thu")
        self.assertEqual(set(self.ids(hits)), {1, 3, 5})
        self.assertEqual(self.ids(hits)[0], 5)                 # lặp từ nhiều nhất: BM25 cao nhất
        self.assertEqual([h["score"] for h in hits], sorted((h["score"] for h in hits), reverse=True))
        self.assertEqual(hits[0]["columns"], {"nam": 2005})

    def test_all_mode_needs_every_term(self):
        self.assertEqual(set(self.ids(self.col.keyword_search("mùa thu", mode="all"))), {1, 5})
        self.assertEqual(self.col.keyword_search("mùa xyz", mode="all"), [])
        self.assertEqual(set(self.ids(self.col.keyword_search("mùa xyz", mode="any"))), {1, 3, 5})

    def test_case_and_diacritics_folded(self):
        self.assertEqual(set(self.ids(self.col.keyword_search("HA NOI", mode="all"))), {1, 2})
        self.assertEqual(self.ids(self.col.keyword_search("cafe")), [4])

    def test_k_limits_and_nonpositive(self):
        self.assertEqual(len(self.col.keyword_search("mùa", k=2)), 2)
        self.assertEqual(self.col.keyword_search("mùa", k=0), [])
        self.assertEqual(self.col.keyword_search("mùa", k=-3), [])

    def test_overwrite_and_delete_update_index(self):
        self.col.upsert([1], self.vecs[:1], [{"nam": 2001}], ["trời mưa ở Huế"])
        self.assertNotIn(1, self.ids(self.col.keyword_search("thu")))
        self.assertEqual(self.ids(self.col.keyword_search("huế")), [1])
        self.col.upsert([1], self.vecs[:1], [{"nam": 2001}])             # ghi đè không kèm văn bản: bỏ văn bản cũ
        self.assertEqual(self.col.keyword_search("huế"), [])
        self.col.delete([5])
        self.assertNotIn(5, self.ids(self.col.keyword_search("thu")))

    def test_filter_is_exact_even_when_top_hits_are_filtered_out(self):
        many = 300
        ids = list(range(100, 100 + many))
        texts = ["alpha " * 5 + "beta"] * 250 + ["alpha"] * 50            # 250 hàng đầu bảng xếp hạng bị lọc bỏ
        years = [1] * 250 + [2] * 50
        self.col.upsert(ids, unit_vectors(many, 5), [{"nam": y} for y in years], texts)
        hits = self.col.keyword_search("alpha", k=10, flt={"nam": 2})
        self.assertEqual(len(hits), 10)
        self.assertTrue(all(h["columns"]["nam"] == 2 for h in hits))
        self.assertEqual(self.col.keyword_search("alpha", k=10, flt={"nam": [3, 4]}), [])
        self.assertEqual(self.col.keyword_search("alpha", k=10, flt={"nam": [5, 4]}), [])    # khoảng rỗng

    def test_user_text_is_never_fts_syntax(self):
        for q in ['AND OR NOT', '"mùa', 'mùa*', '(mùa', 'NEAR(a b)', 'nam:1', 'mùa -thu', "'", '^mùa']:
            self.col.keyword_search(q)                                      # không được ném lỗi cú pháp
        self.assertEqual(self.col.keyword_search("!!! ???"), [])

    def test_bad_input(self):
        for bad in ("", "   ", None, 5, "x" * 5000, "a\ud800b", " ".join(["w"] * 65)):
            with self.assertRaises(BadRequest, msg=repr(bad)[:30]):
                self.col.keyword_search(bad)
        with self.assertRaises(BadRequest):
            self.col.keyword_search("mùa", mode="some")
        with self.assertRaises(BadRequest):
            self.col.keyword_search("mùa", k="3")
        with self.assertRaises(BadRequest):
            self.col.keyword_search("mùa", flt={"không_có": 1})

    def test_empty_collection_and_missing_texts(self):
        empty = self.db.create("t", "empty", DIM)
        self.assertEqual(empty.keyword_search("mùa"), [])
        empty.upsert([1], unit_vectors(1))                                  # có hàng nhưng không có văn bản
        self.assertEqual(empty.keyword_search("mùa"), [])

    def test_survives_reopen_snapshot_and_compaction(self):
        self.col.snapshot()
        self.col.delete([2])
        self.col.compact()
        self.db.close()
        self.db = Database(str(self.tmp / "db"), gpu=GPU, snapshot_every_s=0)
        col = self.db.get("t", "c")
        self.assertEqual(set(self.ids(col.keyword_search("mùa thu"))), {1, 3, 5})
        self.assertNotIn(2, self.ids(col.keyword_search("hà nội")))

    def test_extreme_ids(self):
        big = 2 ** 63 - 1
        self.col.upsert([big, -big], unit_vectors(2, 9), None, ["zzz token", "zzz other"])
        self.assertEqual(set(self.ids(self.col.keyword_search("zzz"))), {big, -big})

    def test_fts5_missing_is_a_clear_error(self):
        with mock.patch.object(self.col.store, "has_fts", False):
            with self.assertRaises(Unavailable):
                self.col.keyword_search("mùa")
            with self.assertRaises(Unavailable):
                self.col.hybrid_search(self.vecs[0], "mùa")

    def test_concurrent_writes_and_keyword_searches(self):
        errors, stop = [], threading.Event()

        def writer():
            try:
                for i in range(200, 330):
                    self.col.upsert([i], unit_vectors(1, i), [{"nam": 7}], [f"tải {i} mùa"])
                    if i % 5 == 0:
                        self.col.delete([i - 3])
            except BaseException as e:
                errors.append(e)
            finally:
                stop.set()

        def reader():
            try:
                while not stop.is_set():
                    for h in self.col.keyword_search("mùa", k=20, flt={"nam": 7}):
                        assert h["columns"]["nam"] == 7
            except BaseException as e:
                errors.append(e)

        threads = [threading.Thread(target=writer)] + [threading.Thread(target=reader) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(120)
        self.assertEqual(errors, [])


class TestStoreMigration(unittest.TestCase):
    def test_file_without_fts_gets_index_on_open(self):
        tmp = Path(tempfile.mkdtemp(prefix="synvec_kwm_"))
        try:
            path = tmp / "data.db"
            db = sqlite3.connect(str(path))
            db.executescript("""
                CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE rows(id INTEGER PRIMARY KEY, seq INTEGER NOT NULL UNIQUE, deleted INTEGER NOT NULL,
                                  vec BLOB, cols BLOB, txt TEXT);
                INSERT INTO rows VALUES (1, 1, 0, x'00', x'', 'con mèo đen');
                INSERT INTO rows VALUES (2, 2, 0, x'00', x'', 'con chó');
                INSERT INTO rows VALUES (3, 3, 1, NULL, NULL, NULL);
                INSERT INTO rows VALUES (4, 4, 0, x'00', x'', NULL);
            """)
            db.commit()
            db.close()
            store = Store(path)
            try:
                self.assertTrue(store.has_fts)
                self.assertEqual({i for i, _ in store.keyword_ids(["con"], "any", 10)}, {1, 2})
                self.assertEqual([i for i, _ in store.keyword_ids(["meo", "con"], "all", 10)], [1])
            finally:
                store.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestHybrid(Base):
    def test_fusion_rules(self):
        v = [dict(id=1, score=0.9, columns={}), dict(id=2, score=0.8, columns={}), dict(id=3, score=0.1, columns={})]
        t = [dict(id=3, score=5.0, columns={}), dict(id=1, score=4.0, columns={}), dict(id=9, score=1.0, columns={})]
        out = fuse(v, t, 10, 1.0, 1.0)
        self.assertEqual([r["id"] for r in out], [1, 3, 2, 9])           # 1: hạng 1+2, 3: hạng 3+1, 2: chỉ vector, 9: chỉ từ khoá
        self.assertAlmostEqual(out[0]["score"], 1 / (RRF_C + 1) + 1 / (RRF_C + 2))
        self.assertIsNone(out[2]["keyword_score"])
        self.assertIsNone(out[3]["vector_score"])
        self.assertEqual([r["id"] for r in fuse(v, t, 2, 1.0, 1.0)], [1, 3])
        only_text = fuse(v, t, 10, 0.0, 1.0)
        self.assertEqual([r["id"] for r in only_text][:3], [3, 1, 9])
        tie = fuse([dict(id=7, score=1, columns={})], [dict(id=5, score=1, columns={})], 10, 1.0, 1.0)
        self.assertEqual([r["id"] for r in tie], [5, 7])                 # điểm bằng nhau: id nhỏ trước

    def test_hybrid_combines_both_sources(self):
        far = unit_vectors(1, 99)[0]
        hits = self.col.hybrid_search(self.vecs[2], "café", k=5)         # gần vector của 3, từ khoá chỉ có ở 4
        by_id = {h["id"]: h for h in hits}
        self.assertEqual(len(hits), 5)                                   # 5 hàng từ vector + hàng 4 từ khoá, cắt còn k
        self.assertIn(3, by_id)
        self.assertIn(4, by_id)
        self.assertIsNotNone(by_id[4]["keyword_score"])
        self.assertIsNotNone(by_id[3]["vector_score"])
        self.assertEqual(hits, sorted(hits, key=lambda h: (-h["score"], h["id"])))
        self.assertEqual(far.shape, (DIM,))

    def test_weights_choose_the_source(self):
        by_vector = self.col.hybrid_search(self.vecs[2], "café", k=1, vector_weight=1.0, keyword_weight=0.0)
        by_words = self.col.hybrid_search(self.vecs[2], "café", k=1, vector_weight=0.0, keyword_weight=1.0)
        self.assertEqual(self.ids(by_vector), [3])
        self.assertEqual(self.ids(by_words), [4])

    def test_filter_applies_to_both_sources(self):
        hits = self.col.hybrid_search(self.vecs[0], "mùa thu", k=10, flt={"nam": [2003, 2005]})
        self.assertTrue(hits)
        self.assertTrue(all(2003 <= h["columns"]["nam"] <= 2005 for h in hits))

    def test_bad_input(self):
        with self.assertRaises(BadRequest):
            self.col.hybrid_search(self.vecs[0], "")
        with self.assertRaises(BadRequest):
            self.col.hybrid_search(self.vecs[:2], "mùa")
        with self.assertRaises(BadRequest):
            self.col.hybrid_search(self.vecs[0], "mùa", vector_weight=-1)
        with self.assertRaises(BadRequest):
            self.col.hybrid_search(self.vecs[0], "mùa", vector_weight=0, keyword_weight=0)
        with self.assertRaises(BadRequest):
            self.col.hybrid_search(self.vecs[0], "mùa", keyword_weight=float("nan"))
        with self.assertRaises(BadRequest):
            self.col.hybrid_search(np.zeros(DIM + 1, np.float32), "mùa")
        self.assertEqual(self.col.hybrid_search(self.vecs[0], "mùa", k=0), [])


class TestOverNetwork(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="synvec_kws_"))
        cls.leader = Server(dict(root=str(cls.tmp / "leader"), host="127.0.0.1", port=0, gpu=GPU, segment_rows=1000,
                                 snapshot_every_s=0, tenants=tenants(KEYS)))
        cls.follower = Server(dict(root=str(cls.tmp / "follower"), host="127.0.0.1", port=0, gpu=None,
                                   snapshot_every_s=0, tenants=tenants(KEYS), follow=[dict(
                                       leader=cls.leader.url, key="a_repl", tenant="a", collections=["kb"],
                                       interval_s=0.05)]))
        cls.c = Client(cls.leader.url, "a_write")
        cls.admin = Client(cls.leader.url, "a_admin")
        cls.admin.create("kb", dim=DIM, columns=["nam"])
        ids = list(DOCS)
        cls.vecs = unit_vectors(len(DOCS))
        cls.c.upsert("kb", ids, cls.vecs, {"nam": [2000 + i for i in ids]}, [DOCS[i] for i in ids])

    @classmethod
    def tearDownClass(cls):
        cls.c.close()
        cls.admin.close()
        cls.follower.stop()
        cls.leader.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_keywords_over_http(self):
        hits = self.c.keyword_search("kb", "mùa thu", k=3, with_text=True)
        self.assertEqual(hits[0]["id"], 5)
        self.assertEqual(hits[0]["text"], DOCS[5])
        self.assertEqual({h["id"] for h in self.c.keyword_search("kb", "mùa thu", mode="all")}, {1, 5})
        self.assertEqual([h["id"] for h in self.c.keyword_search("kb", "mùa", filter={"nam": 2003})], [3])

    def test_hybrid_over_http_matches_direct_call(self):
        hits = self.c.keyword_search("kb", "café", vector=self.vecs[2], k=5)
        direct = self.leader.db.get("a", "kb").hybrid_search(self.vecs[2], "café", k=5)
        self.assertEqual([h["id"] for h in hits], [h["id"] for h in direct])
        self.assertEqual([h["score"] for h in hits], [h["score"] for h in direct])

    def test_errors_over_http(self):
        for body in (dict(query=""), dict(query=5), dict(query="x", mode="zz"), dict(query="x", with_text="yes"),
                     dict(query="x", vector_weight=-1, vector=[0.0] * DIM), dict()):
            with self.assertRaises(SynVecError) as cm:
                self.c.call("POST", "/v1/collections/kb/keywords", body)
            self.assertEqual(cm.exception.status, 400, body)
        with self.assertRaises(SynVecError) as cm:                         # lai bằng văn bản cần mô hình
            self.c.keyword_search("kb", "x", hybrid=True)
        self.assertEqual(cm.exception.status, 400)

    def test_needs_read_right(self):
        with Client(self.leader.url, "b_admin") as other, self.assertRaises(SynVecError) as cm:
            other.call("POST", "/v1/collections/kb/keywords", dict(query="mùa"))
        self.assertEqual(cm.exception.status, 404)                        # dự án khác không thấy bộ sưu tập

    def test_replica_serves_keywords(self):
        follower = Client(self.follower.url, "a_read")
        try:
            import time
            for _ in range(200):
                try:
                    hits = follower.keyword_search("kb", "mùa thu")
                    if len(hits) == 3:
                        break
                except SynVecError:
                    pass
                time.sleep(0.05)
            self.assertEqual({h["id"] for h in hits}, {1, 3, 5})
        finally:
            follower.close()


if __name__ == "__main__":
    unittest.main()
