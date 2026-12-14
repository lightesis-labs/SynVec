"""Tìm theo văn bản với mô hình giả (tất định, không cần torch): lưu văn bản, khôi phục, bản sao, lỗi đầu vào.
Mô hình thật kiểm ở test_models.py."""
import os
import sqlite3
import sys
import tempfile
import threading
import unittest
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from synvec.client import Client, SynVecError
from synvec.collection import BadRequest
from synvec.database import Database
from synvec.server import Follower, hash_key, serve
from synvec.text import TextSearch

GPU = None if os.environ.get("SYNVEC_TEST_GPU") == "none" else int(os.environ.get("SYNVEC_TEST_GPU", "0"))
DIM = 64


def bag(text):
    """Vector túi từ: mỗi từ cộng một hướng ngẫu nhiên cố định."""
    v = np.zeros(DIM, np.float32)
    for word in text.split():
        v += np.random.default_rng(zlib.crc32(word.encode())).standard_normal(DIM).astype(np.float32)
    n = np.linalg.norm(v)
    return v / n if n else v + 1 / DIM ** 0.5


class FakeEmbedder:
    dim = DIM

    def __init__(self, fingerprint="gia-1"):
        self.fingerprint, self.seen = fingerprint, []

    def encode(self, texts, query):
        self.seen.append((list(texts), query))
        rows = [bag(t) for t in texts]
        return (np.stack(rows) if rows else np.empty((0, DIM), np.float32)), sum(len(t) > 100 for t in texts)


class FakeReranker:
    """Điểm = số chữ 'z' trong đoạn văn: thứ tự sau xếp hạng khác hẳn thứ tự theo vector."""

    def encode(self, queries, passages):
        return np.array([p.count("z") for p in passages], np.float32), 0


DOCS = {1: "mèo ngủ trên ghế", 2: "mèo ngủ z", 3: "giá vàng tăng zzz", 4: "mèo ăn cá zz"}


class TestLibrary(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Database(self.tmp.name, gpu=GPU, snapshot_every_s=0)
        self.addCleanup(lambda: self.db.close())
        self.ts = TextSearch(FakeEmbedder(), FakeReranker())
        self.col = self.db.create("t", "kb", DIM, columns=["nam"])
        self.ts.upsert(self.col, list(DOCS), list(DOCS.values()), [{"nam": i} for i in DOCS])

    def search(self, **kw):
        kw.setdefault("texts", ["mèo ngủ"])
        return self.ts.search(self.col, **kw)[0]

    def test_search_with_text_and_rerank(self):
        plain = self.search(k=2, with_text=True)
        self.assertEqual({h["id"] for h in plain}, {1, 2})
        self.assertEqual([h["text"] for h in plain], [DOCS[h["id"]] for h in plain])
        self.assertNotIn("rerank_score", plain[0])
        ranked = self.search(k=2, rerank=True)
        self.assertEqual([h["id"] for h in ranked], [3, 4])
        self.assertEqual([h["rerank_score"] for h in ranked], [3.0, 2.0])
        self.assertNotIn("text", ranked[0])
        self.assertEqual([h["id"] for h in self.search(k=2, rerank=True, flt={"nam": [1, 2]})], [2, 1])
        self.assertEqual(self.search(k=0, rerank=True), [])
        self.assertEqual(self.ts.embedder.seen[-1], (["mèo ngủ"], True))

    def test_candidates_limit_what_is_reranked(self):
        near = [h["id"] for h in self.search(k=2)]
        got = self.search(k=1, rerank=True, candidates=2)
        self.assertEqual(got[0]["id"], max(near, key=lambda i: DOCS[i].count("z")))

    def test_rows_without_text(self):
        self.col.upsert([5], bag("mèo ngủ")[None])
        got = self.search(k=10, rerank=True, with_text=True)
        self.assertEqual(got[-1]["id"], 5)
        self.assertEqual((got[-1]["text"], got[-1]["rerank_score"]), (None, None))
        self.assertEqual(len(got), 5)

    def test_overwrite_delete_and_reopen(self):
        self.col.upsert([1], bag("x")[None])            # ghi đè không kèm văn bản: văn bản cũ bỏ đi
        self.col.delete([2])
        self.ts.upsert(self.col, [3], ["mới"])
        self.assertEqual(self.col.texts([1, 2, 3, 4, 99]), {3: "mới", 4: DOCS[4]})
        self.db.close()
        self.db = Database(self.tmp.name, gpu=GPU, snapshot_every_s=0)
        col = self.db.get("t", "kb")
        self.assertEqual(col.texts([1, 2, 3, 4]), {3: "mới", 4: DOCS[4]})
        col.compact()
        self.assertEqual(col.texts([3, 4]), {3: "mới", 4: DOCS[4]})
        self.assertEqual(self.ts.search(col, ["mới"], k=1, with_text=True)[0][0]["text"], "mới")

    def test_one_embedder_per_collection(self):
        other = TextSearch(FakeEmbedder("gia-2"))
        for call in (lambda: other.upsert(self.col, [9], ["a"]), lambda: other.search(self.col, ["a"])):
            self.assertRaisesRegex(BadRequest, "mô hình", call)
        raw = self.db.create("t", "tho", DIM)
        raw.upsert([1], bag("a")[None])
        self.assertRaisesRegex(BadRequest, "không rõ mô hình", lambda: self.ts.search(raw, ["a"]))
        self.assertRaisesRegex(BadRequest, "không rõ mô hình", lambda: self.ts.upsert(raw, [2], ["b"]))
        self.assertRaisesRegex(BadRequest, "chiều", lambda: self.ts.upsert(self.db.create("t", "k8", 8), [1], ["a"]))
        empty = self.db.create("t", "trong", DIM)
        self.assertEqual(other.search(empty, ["a"]), [[]])          # tìm trên bộ trống không ghi nhận mô hình
        self.assertIsNone(empty.info()["embedder"])
        other.upsert(empty, [1], ["a"])
        self.assertEqual(empty.info()["embedder"], "gia-2")

    def test_bad_input(self):
        seq = self.col.store.seq
        bad = [dict(ids=[7], texts=None), dict(ids=[7], texts=[None]), dict(ids=[7], texts=[5]),
               dict(ids=[7], texts=["a", "b"]), dict(ids=[7], texts="a"), dict(ids=[7], texts=["\ud800"])]
        for args in bad:
            with self.subTest(args=args):
                self.assertRaises(BadRequest, self.ts.upsert, self.col, **args)
        for args in (dict(texts=[None]), dict(texts=None), dict(candidates=0), dict(candidates="5"), dict(k=1.5),
                     dict(texts=None, vectors=bag("a")[None], rerank=True),
                     dict(texts=["a", "b"], vectors=bag("a")[None])):
            with self.subTest(args=args):
                self.assertRaises(BadRequest, self.search, **args)
        self.assertEqual(self.col.store.seq, seq)

    def test_without_models(self):
        ts = TextSearch()
        self.assertRaisesRegex(BadRequest, "mô hình", ts.upsert, self.col, [7], ["a"])
        self.assertRaisesRegex(BadRequest, "mô hình", ts.search, self.col, ["a"])
        ts.upsert(self.col, [7], ["kèm vector"], vectors=bag("mèo ngủ")[None])
        got = ts.search(self.col, vectors=bag("mèo ngủ")[None], k=10, with_text=True)[0]
        self.assertIn("kèm vector", [h["text"] for h in got])
        self.assertRaisesRegex(BadRequest, "xếp hạng", ts.search, self.col, ["a"], rerank=True)
        self.assertEqual(ts.upsert(self.col, [], None)["written"], 0)
        self.assertRaisesRegex(BadRequest, "dài bằng ids", ts.upsert, self.col, [], ["thừa"])

    def test_stale_index_is_rebuilt_by_text_calls(self):
        self.col.stale = "giả lập lỗi giữa lúc đổi chỉ mục"
        self.assertEqual(len(self.search(k=4)), 4)
        self.col.stale = "giả lập"
        self.assertEqual(self.ts.upsert(self.col, [6], ["sau khi dựng lại"])["written"], 1)

    def test_old_database_without_text_column(self):
        folder = Path(self.tmp.name) / "t" / "kb"
        self.db.close()
        with sqlite3.connect(folder / "data.db") as old:
            old.execute("ALTER TABLE rows DROP COLUMN txt")
        old.close()
        self.db = Database(self.tmp.name, gpu=GPU, snapshot_every_s=0)
        col = self.db.get("t", "kb")
        self.assertEqual(col.texts(list(DOCS)), {})
        self.ts.upsert(col, [9], ["có lại"])
        self.assertEqual(col.texts([1, 9]), {9: "có lại"})

    def test_concurrent_callers(self):
        errors = []

        def work(n):
            try:
                for i in range(20):
                    rid = 100 + n * 100 + i
                    self.ts.upsert(self.col, [rid], [f"mã{n}-{i}"])
                    hit = self.ts.search(self.col, [f"mã{n}-{i}"], k=1, with_text=True)[0][0]
                    assert (hit["id"], hit["text"]) == (rid, f"mã{n}-{i}"), hit
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])


class TestServer(unittest.TestCase):
    def start(self, folder, models, **cfg):
        ready, box = threading.Event(), {}

        def on_ready(httpd, db, followers):
            box.update(httpd=httpd, db=db, followers=followers)
            ready.set()

        import synvec.server as server
        real = server.TextSearch
        server.TextSearch = lambda *a: real(*models)         # máy chủ dùng mô hình giả
        try:
            thread = threading.Thread(target=serve, args=(dict(root=folder, port=0, gpu=GPU, snapshot_every_s=0,
                                                               tenants={"t": {"keys": {hash_key("k"): "admin",
                                                                                      hash_key("r"): "replicate"}}},
                                                               **cfg), on_ready))
            thread.start()
            self.assertTrue(ready.wait(60))
        finally:
            server.TextSearch = real

        def stop():
            box["httpd"].shutdown()
            thread.join()

        self.addCleanup(stop)
        url = "http://127.0.0.1:%d" % box["httpd"].server_address[1]
        client = Client(url, "k")
        self.addCleanup(client.close)
        return url, client, box

    def folder(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return tmp.name

    def test_text_over_http_and_replica(self):
        folder, copy = self.folder(), self.folder()      # đăng ký trước để được dọn sau khi máy chủ đã tắt
        url, c, _ = self.start(folder, (FakeEmbedder(), FakeReranker()))
        self.assertEqual(c.create("kb")["dim"], DIM)
        self.assertEqual(c.upsert("kb", list(DOCS), texts=list(DOCS.values()))["written"], 4)
        hits = c.search("kb", text="mèo ngủ", k=2, rerank=True, with_text=True)
        self.assertEqual([(h["id"], h["text"]) for h in hits], [(3, DOCS[3]), (4, DOCS[4])])
        many = c.search_many("kb", texts=["mèo ngủ", "giá vàng"], k=1)
        self.assertEqual([r[0]["id"] for r in many][1], 3)
        self.assertEqual(c.search_many("kb", texts=[], k=1), [])
        mixed = c.search("kb", bag("giá vàng"), k=1, text="mèo", with_text=True)
        self.assertEqual(mixed[0]["id"], 3)                  # có vector thì tìm theo vector
        c.upsert("kb", [8], bag("tự tính")[None], texts=["tự tính"])
        self.assertEqual(c.call("POST", "/v1/collections/kb/upsert",
                                dict(rows=[dict(id=9, text="theo hàng")]))["written"], 1)
        self.assertEqual(c.call("POST", "/v1/collections/kb/upsert", dict(rows=[]))["written"], 0)
        for bad in (dict(text="a", rerank="yes"), dict(text="a", with_text=1), dict(text=5), dict(texts="ab"),
                    dict(text="a", candidates=-1), {}):
            with self.subTest(bad=bad), self.assertRaises(SynVecError) as ctx:
                c.call("POST", "/v1/collections/kb/search", bad)
            self.assertEqual(ctx.exception.status, 400)

        db = Database(copy, gpu=GPU, snapshot_every_s=0)
        self.addCleanup(db.close)
        follower = Follower(db, dict(leader=url, key="r", tenant="t", collections=["kb"]), threading.Event())
        self.addCleanup(follower.client.close)
        follower.sync_once()
        col = db.get("t", "kb")
        self.assertEqual(col.texts([1, 8, 9]), {1: DOCS[1], 8: "tự tính", 9: "theo hàng"})
        self.assertEqual(col.info()["embedder"], "gia-1")
        self.assertEqual(TextSearch(FakeEmbedder()).search(col, ["theo hàng"], k=1)[0][0]["id"], 9)
        self.assertRaisesRegex(BadRequest, "chỉ đọc", TextSearch(FakeEmbedder()).upsert, col, [1], ["a"])


if __name__ == "__main__":
    unittest.main()
