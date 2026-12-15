"""VectorStore của LangChain chạy trên máy chủ SynVec (cần cài langchain-core).

    from synvec.client import Client
    from synvec.integrations.langchain import SynVecVectorStore

    client = Client("http://127.0.0.1:7700", key)
    client.create("kb", dim=768, columns=["nam"])            # một lần, bằng khoá admin
    store = SynVecVectorStore(client, "kb", embedding)        # embedding: đối tượng Embeddings của LangChain
    store.add_texts(["đoạn văn"], [{"nam": 2024}])
    store.similarity_search("câu hỏi", k=4, filter={"nam": [2020, 2025]})

Khác với nhiều VectorStore:
  - id là số nguyên 64 bit (nhận cả chuỗi chữ số); không đưa id thì sinh ngẫu nhiên.
  - metadata chỉ lưu được vào các cột của bộ sưu tập: cột số nhận số nguyên, cột chữ nhận chuỗi, cột tags nhận danh
    sách chuỗi. Khoá khác làm add_texts báo lỗi, trừ khi đặt ignore_extra_metadata=True (khi đó bị bỏ). Cột không
    được đưa giá trị: cột số nhận 0, cột chữ và cột tags để trống (trả về None, [] trong metadata).
  - điểm trả về là tích vô hướng (lớn hơn là gần hơn), không đổi về thang 0..1.
  - delete() bắt buộc nêu id; không có get_by_ids.
"""
import secrets
from operator import index

import numpy as np

# loại cột -> (giá trị khi metadata không có, kiểm giá trị, tên loại để báo lỗi)
KINDS = {
    "int": (0, lambda v: isinstance(v, (int, np.integer)) and not isinstance(v, bool), "số nguyên"),
    "text": (None, lambda v: v is None or isinstance(v, str), "chuỗi"),
    "tags": (None, lambda v: v is None or (isinstance(v, (list, tuple)) and all(isinstance(t, str) for t in v)),
             "danh sách chuỗi"),
}

try:
    from langchain_core.documents import Document
    from langchain_core.vectorstores import VectorStore
except ImportError as e:
    raise ImportError("synvec.integrations.langchain cần langchain-core: pip install langchain-core") from e


def to_id(value):
    """id của LangChain (chuỗi) -> số nguyên của SynVec."""
    try:
        return int(value) if isinstance(value, str) else index(value)
    except (TypeError, ValueError):
        raise ValueError(f"id của SynVec phải là số nguyên, không phải {value!r}") from None


class SynVecVectorStore(VectorStore):
    """client: synvec.client.Client; collection: bộ sưu tập đã tạo; batch_size: số đoạn mỗi lần gửi."""

    def __init__(self, client, collection, embedding, *, ignore_extra_metadata=False, batch_size=1000):
        if batch_size < 1:
            raise ValueError("batch_size phải là số dương")
        self.client, self.collection, self.embedding = client, collection, embedding
        self.ignore_extra_metadata, self.batch_size = ignore_extra_metadata, batch_size

    @property
    def embeddings(self):
        return self.embedding

    def _columns(self, metadatas):
        """[{khoá: giá trị}] -> {cột: [giá trị từng hàng]}; None nếu không có gì để ghi."""
        if not any(metadatas):
            return None
        # info trả cột như lúc tạo: tên (cột số) hoặc {"name", "type"}
        types = dict((c, "int") if isinstance(c, str) else (c["name"], c["type"])
                     for c in self.client.info(self.collection)["columns"])
        for meta in metadatas:
            extra = sorted(set(meta or {}) - set(types))
            if extra and not self.ignore_extra_metadata:
                raise ValueError(f"metadata có khoá không phải cột của {self.collection}: {extra}")
        columns = {}
        for name, kind in types.items():
            missing, fits, wanted = KINDS[kind]
            columns[name] = [(meta or {}).get(name, missing) for meta in metadatas]
            if not all(fits(v) for v in columns[name]):
                raise ValueError(f"metadata {name} phải là {wanted}")
        return columns or None

    def add_texts(self, texts, metadatas=None, *, ids=None, **kwargs):
        if kwargs:
            raise TypeError(f"add_texts không nhận tham số {sorted(kwargs)}")
        texts = list(texts)
        metadatas = [None] * len(texts) if metadatas is None else list(metadatas)
        ids = [None] * len(texts) if ids is None else list(ids)
        if len(metadatas) != len(texts) or len(ids) != len(texts):
            raise ValueError("số metadata và số id phải bằng số đoạn văn")
        ids = [secrets.randbits(62) if i is None else to_id(i) for i in ids]     # LangChain gửi None cho tài liệu chưa có id
        columns = self._columns(metadatas)                  # kiểm hết trước khi tốn công tạo vector và ghi
        for lo in range(0, len(texts), self.batch_size):
            part = slice(lo, lo + self.batch_size)
            vectors = np.asarray(self.embedding.embed_documents(texts[part]), np.float32)
            self.client.upsert(self.collection, ids[part], vectors, texts=texts[part],
                               columns=None if columns is None else {n: v[part] for n, v in columns.items()})
        return [str(i) for i in ids]

    def delete(self, ids=None, **kwargs):
        if ids is None or kwargs:
            raise ValueError("delete của SynVec chỉ nhận danh sách id (muốn xoá tất cả thì xoá bộ sưu tập)")
        self.client.delete(self.collection, [to_id(i) for i in ids])
        return True

    def similarity_search_with_score_by_vector(self, embedding, k=4, filter=None, **options):
        """options chuyển thẳng cho Client.search (refine, coarse, probe, min_score, group_by, diversity,
        exclude_ids, program, args)."""
        hits = self.client.search(self.collection, embedding, k=k, filter=filter, with_text=True, **options)
        return [(Document(id=str(h["id"]), page_content=h["text"] or "", metadata=h["columns"]), h["score"])
                for h in hits]

    def similarity_search_with_score(self, query, k=4, filter=None, **options):
        return self.similarity_search_with_score_by_vector(self.embedding.embed_query(query), k, filter, **options)

    def similarity_search_by_vector(self, embedding, k=4, filter=None, **options):
        return [d for d, _ in self.similarity_search_with_score_by_vector(embedding, k, filter, **options)]

    def similarity_search(self, query, k=4, filter=None, **options):
        return [d for d, _ in self.similarity_search_with_score(query, k, filter, **options)]

    @classmethod
    def from_texts(cls, texts, embedding, metadatas=None, *, client, collection, ids=None, **options):
        """Ghi vào một bộ sưu tập đã có rồi trả VectorStore. options: ignore_extra_metadata, batch_size."""
        store = cls(client, collection, embedding, **options)
        store.add_texts(texts, metadatas, ids=ids)
        return store
