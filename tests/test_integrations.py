"""VectorStore của LangChain trên máy chủ thật. Máy không cài langchain-core thì bỏ qua cả tệp."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
try:
    import langchain_core  # noqa: F401
except ImportError:
    raise unittest.SkipTest("chưa cài langchain-core") from None
from langchain_core.documents import Document  # noqa: E402
from langchain_core.embeddings import Embeddings  # noqa: E402

from synvec.client import Client, SynVecError  # noqa: E402
from synvec.integrations.langchain import SynVecVectorStore  # noqa: E402
from test_server import KEYS, Server, tenants  # noqa: E402

WORDS = ("mèo", "chó", "cá", "chim")


class Toy(Embeddings):
    """Mỗi từ biết trước là một chiều; ghi lại cỡ từng lô."""

    def __init__(self):
        self.batches = []

    def embed_documents(self, texts):
        self.batches.append(len(texts))
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        return [1.0 if word in text else 0.0 for word in WORDS]


class LangChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="synvec_lc_"))
        cls.server = Server(dict(root=str(cls.tmp / "data"), host="127.0.0.1", port=0, gpu=None, snapshot_every_s=0,
                                 tenants=tenants(KEYS)))
        cls.client = Client(cls.server.url, "a_admin")

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.server.stop()
        shutil.rmtree(cls.tmp)

    def store(self, name, **options):
        self.client.create(name, len(WORDS), ["nam", "xa"], scale=1.0)
        return SynVecVectorStore(self.client, name, Toy(), **options)

    def test_add_search_filter_and_delete(self):
        store = self.store("kb")
        ids = store.add_texts(["mèo đen", "chó vàng", "cá kho"], [{"nam": 2020}, {"nam": 2024, "xa": 3}, {}],
                              ids=["1", "2", "3"])
        self.assertEqual(ids, ["1", "2", "3"])
        doc = store.similarity_search("chó", k=1)[0]
        self.assertEqual((doc.id, doc.page_content, doc.metadata), ("2", "chó vàng", {"nam": 2024, "xa": 3}))
        doc, score = store.similarity_search_with_score("mèo", k=1)[0]
        self.assertEqual(doc.id, "1")
        self.assertAlmostEqual(score, 1.0, places=2)
        self.assertEqual([d.id for d in store.similarity_search("chó", k=3, filter={"nam": [2000, 2021]})], ["1"])
        self.assertEqual(store.similarity_search_by_vector([0, 0, 1, 0], k=1)[0].id, "3")
        self.assertEqual(store.as_retriever(search_kwargs={"k": 1}).invoke("cá")[0].id, "3")
        self.assertTrue(store.delete(["2"]))
        self.assertNotIn("2", [d.id for d in store.similarity_search("chó", k=3)])

    def test_documents_without_ids_get_fresh_ones_and_large_adds_are_split(self):
        store = self.store("lon", batch_size=2)
        ids = store.add_documents([Document(page_content=w) for w in WORDS] + [Document(page_content="mèo", id=None)])
        self.assertEqual(len(set(ids)), 5)
        self.assertEqual(store.embeddings.batches, [2, 2, 1])
        self.assertEqual(self.client.info("lon")["rows"], 5)
        self.assertEqual(store.add_texts([]), [])

    def test_from_texts_and_from_documents(self):
        self.client.create("tu-van-ban", len(WORDS), ["nam"])
        store = SynVecVectorStore.from_texts(["chim sẻ"], Toy(), [{"nam": np.int64(1999)}], client=self.client,
                                             collection="tu-van-ban")
        self.assertEqual(store.similarity_search("chim", k=1)[0].metadata, {"nam": 1999})
        store = SynVecVectorStore.from_documents([Document(page_content="cá", metadata={"nam": 1}, id="9")], Toy(),
                                                 client=self.client, collection="tu-van-ban")
        self.assertEqual(store.similarity_search("cá", k=1)[0].id, "9")

    def test_metadata_that_cannot_be_stored_is_refused_before_anything_is_written(self):
        store = self.store("chat")
        for metadata in ({"nguon": 1}, {"nam": "2024"}, {"nam": 1.5}, {"nam": True}):
            with self.subTest(metadata), self.assertRaises(ValueError):
                store.add_texts(["mèo"], [metadata])
        self.assertEqual((self.client.info("chat")["rows"], store.embeddings.batches), (0, []))
        lenient = SynVecVectorStore(self.client, "chat", Toy(), ignore_extra_metadata=True)
        lenient.add_texts(["mèo"], [{"nguon": "tệp.pdf", "nam": 5}], ids=["4"])
        self.assertEqual(lenient.similarity_search("mèo", k=1)[0].metadata, {"nam": 5, "xa": 0})

    def test_text_and_tag_columns(self):
        self.client.create("nhan", len(WORDS), ["nam", {"name": "nguoi", "type": "text"},
                                                {"name": "the", "type": "tags"}], scale=1.0)
        store = SynVecVectorStore(self.client, "nhan", Toy())
        store.add_texts(["mèo", "chó"], [{"nguoi": "an", "the": ["x", "y"]}, {"nam": 3}], ids=["1", "2"])
        doc = store.similarity_search("mèo", k=1, filter={"the": "y"})[0]
        self.assertEqual(doc.metadata, {"nam": 0, "nguoi": "an", "the": ["x", "y"]})
        doc = store.similarity_search("mèo", k=2, exclude_ids=[1])[0]
        self.assertEqual(doc.metadata, {"nam": 3, "nguoi": None, "the": []})
        for metadata in ({"nguoi": 1}, {"the": "x"}, {"the": [1]}, {"nam": None}):
            with self.subTest(metadata), self.assertRaises(ValueError):
                store.add_texts(["cá"], [metadata])

    def test_bad_input(self):
        store = self.store("loi")
        for call in (lambda: store.add_texts(["a"], ids=["khong-phai-so"]), lambda: store.add_texts(["a"], ids=[1.5]),
                     lambda: store.add_texts(["a", "b"], ids=["1"]), lambda: store.add_texts(["a"], [{}, {}]),
                     lambda: store.delete(), lambda: SynVecVectorStore(self.client, "loi", Toy(), batch_size=0)):
            with self.assertRaises(ValueError):
                call()
        with self.assertRaises(TypeError):
            store.add_texts(["a"], namespace="x")
        with self.assertRaises(SynVecError):
            SynVecVectorStore(self.client, "khong-co", Toy()).add_texts(["a"])


if __name__ == "__main__":
    unittest.main()
