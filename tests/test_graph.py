"""Chỉ mục đồ thị trên card (gần đúng): độ tìm đúng, và mọi trường hợp đồ thị không phục vụ được phải giống hệt
tìm chính xác. Cần card NVIDIA; không có thì bỏ qua."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import synvec_paths  # noqa: E402,F401
from synvec import BadRequest, Database  # noqa: E402

DIM, ROWS, K = 64, 6000, 10


def have_gpu():
    try:
        from synbit import rust_core
        rust_core.compile_source("def f(t: index, out: i32s) -> None:\n    out[t] = 0\n")
        from synvec.database import Database as D
        root = tempfile.mkdtemp()
        try:
            db = D(root, snapshot_every_s=0)
            ok = db.gpu is not None
            db.close()
            return ok
        finally:
            shutil.rmtree(root, ignore_errors=True)
    except Exception:
        return False


@unittest.skipUnless(have_gpu(), "không có card NVIDIA")
class GraphIndex(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.db = Database(self.root, snapshot_every_s=0, segment_rows=4096, result_cache=0)
        self.col = self.db.create("t", "c", DIM, columns=("g",), normalize=True)
        rng = np.random.default_rng(3)
        self.base = rng.standard_normal((32, DIM))
        self.rng = rng
        self.col.upsert(range(ROWS), self.vectors(ROWS), [dict(g=i % 4) for i in range(ROWS)])
        self.queries = self.vectors(100)

    def tearDown(self):
        self.db.close()
        shutil.rmtree(self.root, ignore_errors=True)

    def vectors(self, n):
        """Dữ liệu có cụm (như vector nhúng thật): tâm chung cộng nhiễu."""
        v = self.base[self.rng.integers(0, len(self.base), n)] + 0.7 * self.rng.standard_normal((n, DIM))
        return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)

    def ids(self, **options):
        return [[h["id"] for h in hits] for hits in self.col.search_many(self.queries, K, **options)]

    def recall(self, found, truth):
        return sum(len(set(a) & set(b)) for a, b in zip(found, truth)) / sum(len(b) for b in truth)

    def test_recall_and_default_unchanged(self):
        exact = self.ids()
        info = self.col.build_graph()
        self.assertEqual((info["rows"], info["new_rows"], info["usable"]), (ROWS, 0, True))
        self.assertEqual(self.ids(), exact)                            # không xin thì không đổi
        with mock.patch.object(self.db, "search_graph", wraps=self.db.search_graph) as walked:
            near = self.ids(graph=64)
        self.assertTrue(walked.called)                                 # không âm thầm quay về tìm chính xác
        self.assertGreaterEqual(self.recall(near, exact), 0.9)
        self.assertEqual(self.ids(graph=64), near)                     # cùng đồ thị, cùng câu: cùng kết quả
        self.assertEqual([h["id"] for h in self.col.search(self.queries[0], K, graph=64)], near[0])

    def test_card_and_host_rerank_identical(self):
        self.col.build_graph()
        self.col.upsert(range(ROWS, ROWS + 200), self.vectors(200), [dict(g=0)] * 200)       # có cả hàng chưa vào đồ thị

        def hits():
            return [[(h["id"], h["score"]) for h in r] for r in self.col.search_many(self.queries, K, graph=64)]
        with mock.patch.object(self.db, "rerank_rows", wraps=self.db.rerank_rows) as card:
            on_card = hits()
        self.assertTrue(card.called)
        with mock.patch.object(self.db, "rerank_rows", return_value=None):    # vector không nằm trên card
            self.assertEqual(hits(), on_card)                                 # giống từng bit
        exact = [{h["id"]: h["score"] for h in r} for r in self.col.search_many(self.queries, K)]
        for found, truth in zip(on_card, exact):
            self.assertTrue(all(truth[i] == s for i, s in found if i in truth))

    def test_deleted_excluded_and_new_rows(self):
        self.col.build_graph()
        first = self.col.search(self.queries[0], K, graph=64)
        gone, skipped = first[0]["id"], first[1]["id"]
        self.col.delete([gone])
        found = [h["id"] for h in self.col.search(self.queries[0], K, graph=64, exclude_ids=[skipped])]
        self.assertEqual(len(found), K)
        self.assertNotIn(gone, found)
        self.assertNotIn(skipped, found)
        self.col.upsert([ROWS + 1, first[2]["id"]], np.stack([self.queries[0], -self.queries[0]]), [dict(g=0), dict(g=0)])
        found = [h["id"] for h in self.col.search(self.queries[0], K, graph=64)]
        self.assertEqual(found[0], ROWS + 1)                           # hàng ghi sau khi dựng vẫn thấy
        self.assertNotIn(first[2]["id"], found)                        # bản cũ của hàng ghi đè không còn
        self.assertGreater(self.col.info()["graph"]["new_rows"], 0)

    def test_falls_back_to_exact(self):
        self.col.build_graph()
        flt = {"g": 1}
        self.assertEqual(self.ids(graph=64, flt=flt), self.ids(flt=flt))
        self.assertEqual(self.ids(graph=64, group_by="g"), self.ids(group_by="g"))
        self.col.upsert(range(ROWS, ROWS + 5000), self.vectors(5000), [dict(g=0)] * 5000)   # quá nhiều hàng mới
        self.assertEqual(self.ids(graph=64), self.ids())
        self.assertIsNone(self.col.info()["graph"])

    def reopen(self):
        self.db.close()
        self.db = Database(self.root, snapshot_every_s=0, segment_rows=4096, result_cache=0)
        self.col = self.db.get("t", "c")

    def test_saved_and_reloaded(self):
        self.col.build_graph()
        self.col.upsert(range(ROWS, ROWS + 50), self.vectors(50), [dict(g=0)] * 50)
        self.col.delete([1, 2, 3])
        near = self.ids(graph=64)
        with mock.patch("synvec.graph.neighbours", side_effect=AssertionError("không được dựng lại")):
            self.reopen()
        self.assertEqual(self.col.info()["recovery"]["graph"], "đã nạp")
        info = self.col.info()["graph"]
        self.assertEqual((info["rows"], info["new_rows"], info["saved"]), (ROWS, 50, True))
        with mock.patch.object(self.db, "search_graph", wraps=self.db.search_graph) as walked:
            self.assertEqual(self.ids(graph=64), near)
        self.assertTrue(walked.called)

    def test_reload_without_snapshot_on_close(self):
        self.col.build_graph()                                          # tự chụp, nên tắt đột ngột vẫn nạp được
        near = self.ids(graph=64)
        self.col.close(snapshot=False)
        self.reopen()
        self.assertEqual(self.col.info()["recovery"]["graph"], "đã nạp")
        self.assertEqual(self.ids(graph=64), near)

    def test_bad_or_outdated_file_is_dropped(self):
        path = self.col.dir / "graph.bin"
        exact = self.ids()
        self.col.build_graph()
        self.db.close()
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 1
        path.write_bytes(data)
        self.reopen()
        self.assertIn("CRC32", self.col.info()["recovery"]["graph"])
        self.assertIsNone(self.col.info()["graph"])
        self.assertFalse(path.exists())
        self.assertEqual(self.ids(graph=64), exact)
        self.col.build_graph()                                          # nén xếp lại các đoạn: đồ thị cũ không khớp
        self.col.delete(range(0, ROWS, 2))
        self.col.compact()
        self.reopen()
        self.assertIn("bỏ đồ thị đã lưu", self.col.info()["recovery"]["graph"])
        self.assertFalse(path.exists())
        self.assertEqual(self.ids(graph=64), self.ids())

    def test_drop_removes_file(self):
        self.col.build_graph()
        self.col.drop_graph()
        self.reopen()
        self.assertIsNone(self.col.info()["graph"])
        self.assertNotIn("graph", self.col.info()["recovery"])

    def test_compaction_drop_and_errors(self):
        self.col.build_graph()
        self.col.delete(range(0, ROWS, 2))
        self.col.compact()
        self.assertEqual(self.ids(graph=64), self.ids())
        self.assertEqual(self.col.build_graph()["rows"], ROWS // 2)
        self.col.drop_graph()
        self.assertIsNone(self.col.info()["graph"])
        self.assertEqual(self.ids(graph=64), self.ids())
        with self.assertRaises(BadRequest):
            self.col.search(self.queries[0], K, graph=64, probe=1)
        with self.assertRaises(BadRequest):
            self.col.search(self.queries[0], K, graph=0)
        small = self.db.create("t", "small", DIM, normalize=True)
        small.upsert(range(10), self.vectors(10))
        with self.assertRaises(BadRequest):
            small.build_graph()


if __name__ == "__main__":
    unittest.main()
