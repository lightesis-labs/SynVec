"""Tìm theo văn bản trên một bộ sưu tập: tạo vector cho văn bản, tìm, và (tuỳ chọn) xếp hạng lại.

    ts = TextSearch(*synvec.models.load(cfg["models"], gpu=0))
    col = db.create("du-an", "kb", ts.embedder.dim)
    ts.upsert(col, ids, ["đoạn văn 1", "đoạn văn 2"])
    ts.search(col, ["câu hỏi"], k=5, rerank=True, with_text=True)[0]

Mô hình chỉ cần có: embedder.dim, .fingerprint, .encode(texts, query) -> (float32 [n, dim], số bị cắt ngắn);
reranker.encode(câu hỏi, đoạn văn) -> (float32 [n], số bị cắt ngắn). Không có mô hình vẫn lưu và trả được văn bản.
"""
from .collection import BadRequest, clean_ids, clean_texts, is_int

CANDIDATES, MAX_CANDIDATES = 50, 1000


class TextSearch:
    def __init__(self, embedder=None, reranker=None):
        self.embedder, self.reranker = embedder, reranker

    def _embed(self, col, texts, query):
        if self.embedder is None:
            raise BadRequest("chưa cấu hình mô hình tạo vector (models.embed): hãy gửi kèm vector")
        if col.dim != self.embedder.dim:
            raise BadRequest(f"mô hình tạo vector {self.embedder.dim} chiều, bộ sưu tập có {col.dim} chiều")
        col.claim_embedder(self.embedder.fingerprint, write=not query)
        return self.embedder.encode(texts, query)

    def _document_vectors(self, col, ids, texts, vectors):
        """(ids, vectors, texts, số bị cắt ngắn) để ghi. vectors None: mô hình tạo từ texts (khi đó hàng nào cũng
        phải có văn bản)."""
        if vectors is not None:
            return ids, vectors, texts, 0
        ids = clean_ids(ids)
        texts = clean_texts(texts, len(ids))
        if None in texts:
            raise BadRequest("thiếu vector hoặc văn bản")
        vectors, truncated = self._embed(col, texts, query=False) if ids else ([], 0)
        return ids, vectors, texts, truncated

    def upsert(self, col, ids, texts=None, cols=None, vectors=None, ttl_s=None):
        """vectors None: tạo từ texts. "truncated": số văn bản dài quá giới hạn của mô hình, vector chỉ đại diện cho
        phần đầu."""
        ids, vectors, texts, truncated = self._document_vectors(col, ids, texts, vectors)
        return dict(col.upsert(ids, vectors, cols, texts, ttl_s), truncated=truncated)

    def add_if_new(self, col, ids, min_score, texts=None, cols=None, vectors=None, ttl_s=None, flt=None, same=()):
        """Như upsert nhưng chỉ ghi hàng chưa có (xem Collection.add_if_new)."""
        ids, vectors, texts, truncated = self._document_vectors(col, ids, texts, vectors)
        return dict(col.add_if_new(ids, vectors, min_score, cols, texts, ttl_s, flt, same), truncated=truncated)

    def search(self, col, texts=None, k=10, flt=None, refine=True, rerank=False, candidates=None, with_text=False,
               vectors=None, coarse=None, probe=None, **options):
        """Một danh sách kết quả cho mỗi câu. vectors None: tạo từ texts. rerank: lấy `candidates` kết quả gần
        nhất theo vector rồi để mô hình chấm lại từng cặp (câu hỏi, văn bản), giữ k cao nhất; hàng không có văn bản
        mang rerank_score None và xếp sau. options: chuyển cho Collection.search_many (min_score, group_by,
        diversity, exclude_ids, program, args); rerank xếp lại các ứng viên mà những tuỳ chọn này đã chọn."""
        if not is_int(k):
            raise BadRequest("k phải là số nguyên")
        if texts is not None:
            texts = clean_texts(texts, len(texts))
            if None in texts:
                raise BadRequest("câu hỏi phải là chuỗi")
        if rerank:
            if self.reranker is None:
                raise BadRequest("chưa cấu hình mô hình xếp hạng lại (models.rerank)")
            if texts is None:
                raise BadRequest("xếp hạng lại cần câu hỏi dạng văn bản (text)")
        if candidates is None:
            candidates = CANDIDATES
        if not is_int(candidates) or candidates < 1:
            raise BadRequest("candidates phải là số nguyên dương")
        if vectors is None:
            if texts is None:
                raise BadRequest("thiếu vector hoặc text")
            vectors = self._embed(col, texts, query=True)[0] if texts else []
        elif texts is not None and len(vectors) != len(texts):
            raise BadRequest("số vector khác số câu hỏi dạng văn bản")
        want = min(max(k, candidates), MAX_CANDIDATES) if rerank and k > 0 else k
        results = col.search_many(vectors, want, flt, refine, coarse, probe, **options)
        if rerank or with_text:
            found = col.texts({h["id"] for hits in results for h in hits})
            if rerank:
                self._rerank(texts, results, found)
                results = [hits[:max(k, 0)] for hits in results]
            if with_text:
                for hits in results:
                    for h in hits:
                        h["text"] = found.get(h["id"])
        return results

    def _rerank(self, queries, results, found):
        pairs = []
        for query, hits in zip(queries, results):
            for h in hits:
                h["rerank_score"] = None
                if h["id"] in found:
                    pairs.append((query, found[h["id"]], h))
        if pairs:
            scores, _ = self.reranker.encode([q for q, _, _ in pairs], [t for _, t, _ in pairs])
            for (_, _, h), score in zip(pairs, scores):
                h["rerank_score"] = float(score)
        for hits in results:                        # sort ổn định: hàng không có văn bản giữ thứ tự theo vector
            hits.sort(key=lambda h: (1, 0.0, 0) if h["rerank_score"] is None else (0, -h["rerank_score"], h["id"]))

    def keyword_search(self, col, query, k=10, flt=None, mode="any", vectors=None, hybrid=False, refine=True,
                       vector_weight=1.0, keyword_weight=1.0, with_text=False, coarse=None, probe=None,
                       exclude_ids=None):
        """Tìm từ khoá trong văn bản đi kèm. Có `vectors` (đúng một vector) hoặc hybrid=True (mô hình tạo vector từ
        chính `query`) thì tìm lai: trộn thứ hạng theo vector và theo từ khoá (xem keyword.py). Trả về một danh sách."""
        if not isinstance(query, str):
            raise BadRequest("từ khoá phải là chuỗi")
        if vectors is None and hybrid:
            vectors = self._embed(col, [query], query=True)[0]
        if vectors is None:
            if coarse is not None or probe is not None:
                raise BadRequest("coarse, probe chỉ dùng khi tìm kèm vector")
            hits = col.keyword_search(query, k, flt, mode, exclude_ids)
        else:
            if len(vectors) != 1:
                raise BadRequest("tìm lai nhận đúng một vector")
            hits = col.hybrid_search(vectors[0], query, k, flt, mode, refine, vector_weight, keyword_weight, coarse,
                                     probe, exclude_ids)
        if with_text:
            found = col.texts({h["id"] for h in hits})
            for h in hits:
                h["text"] = found.get(h["id"])
        return hits
