"""Mô hình thật (e5-base và bge-reranker-v2-m3). Chỉ chạy khi có torch và biến SYNVEC_MODELS trỏ tới thư mục chứa
hai mô hình. Đây là kiểm tra "đã ghép đúng cách" trên vài câu, không phải đo chất lượng mô hình."""
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODELS = os.environ.get("SYNVEC_MODELS")
try:
    import torch
    CUDA = torch.cuda.is_available()
except ImportError:
    CUDA = False

DOCS = ["Lãi suất tiết kiệm kỳ hạn mười hai tháng vừa được ngân hàng điều chỉnh giảm.",
        "Mèo con thường ngủ hơn mười sáu tiếng mỗi ngày.",
        "Để nấu phở, người ta ninh xương bò nhiều giờ cùng quế và hoa hồi.",
        "Card đồ hoạ tính hàng nghìn phép nhân song song nên tìm vector rất nhanh.",
        "Người lao động được nghỉ mười hai ngày phép mỗi năm nếu làm đủ mười hai tháng.",
        "How to reset a forgotten router password: hold the reset button for ten seconds."]
QUESTIONS = [("gửi tiền ngân hàng được bao nhiêu phần trăm", 0), ("mèo ngủ bao lâu", 1), ("cách làm nước dùng phở", 2),
             ("vì sao GPU tìm kiếm nhanh", 3), ("một năm tôi có mấy ngày phép", 4),
             ("quên mật khẩu bộ phát wifi thì làm sao", 5)]


@unittest.skipUnless(MODELS and CUDA, "cần torch có CUDA và SYNVEC_MODELS")
class TestRealModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from bench_models import specs
        from synvec import models
        from synvec.database import Database
        from synvec.text import TextSearch
        cls.specs = specs(Path(MODELS), "float32")
        cls.ts = TextSearch(*models.load(cls.specs, 0))
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = Database(cls.tmp.name, gpu=0, snapshot_every_s=0)
        cls.col = cls.db.create("t", "kb", cls.ts.embedder.dim)
        cls.ts.upsert(cls.col, range(len(DOCS)), DOCS)

    @classmethod
    def tearDownClass(cls):
        cls.db.close()
        cls.tmp.cleanup()

    def test_right_passage_comes_first(self):
        questions = [q for q, _ in QUESTIONS]
        for rerank in (False, True):
            with self.subTest(rerank=rerank):
                got = self.ts.search(self.col, questions, k=1, rerank=rerank, with_text=True)
                self.assertEqual([r[0]["id"] for r in got], [want for _, want in QUESTIONS])

    def test_same_bits_alone_or_among_concurrent_callers(self):
        alone = [self.ts.search(self.col, [q], k=6, rerank=True)[0] for q, _ in QUESTIONS]
        got = [None] * len(QUESTIONS)

        def work(i):
            got[i] = self.ts.search(self.col, [QUESTIONS[i][0]], k=6, rerank=True)[0]

        threads = [threading.Thread(target=work, args=(i,)) for i in range(len(QUESTIONS))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(got, alone)

    def test_long_text_is_cut_and_reported(self):
        out = self.ts.upsert(self.db.create("t", "dai", self.ts.embedder.dim), [1], ["phở bò " * 2000])
        self.assertEqual((out["written"], out["truncated"]), (1, 1))

    def test_fingerprint_follows_how_passages_are_embedded(self):
        from synvec.models import Embedder
        same = Embedder(self.specs["embed"], "cuda:0").fingerprint
        other = Embedder(dict(self.specs["embed"], passage_prefix=""), "cuda:0").fingerprint
        self.assertEqual(same, self.ts.embedder.fingerprint)
        self.assertNotEqual(other, same)

    def test_server_loads_models_from_config(self):
        from synvec.client import Client
        from synvec.server import hash_key, serve
        ready, box = threading.Event(), {}
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(root=tmp, port=0, gpu=0, snapshot_every_s=0, models=self.specs,
                       tenants={"t": {"keys": {hash_key("k"): "admin"}}})
            thread = threading.Thread(target=serve, args=(cfg, lambda h, d, f: (box.update(h=h), ready.set())))
            thread.start()
            try:
                self.assertTrue(ready.wait(300))
                with Client("http://127.0.0.1:%d" % box["h"].server_address[1], "k") as c:
                    c.create("kb")
                    c.upsert("kb", range(len(DOCS)), texts=DOCS)
                    hit = c.search("kb", text=QUESTIONS[2][0], k=1, rerank=True, with_text=True)[0]
                    self.assertEqual(hit["text"], DOCS[2])
            finally:
                if "h" in box:
                    box["h"].shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
