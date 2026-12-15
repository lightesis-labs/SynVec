"""Vector nhiều chiều (cỡ các mô hình nhúng phổ biến): đúng như bản tham chiếu trên card, chép tạm và CPU.

Trên ~1040 chiều, điểm 8 bit có thể vượt 2^24 nên cộng bằng float32 một mạch không còn chính xác: bộ dữ liệu
`extreme` cố tình đẩy điểm lên sát mức lớn nhất và chỉ khác nhau vài đơn vị.
"""
import unittest

import numpy as np

from test_core import MODES, Base, Reference, clustered

from synvec import BadRequest
from synvec import collection as collection_module

DIMS = (1040, 1041, 1536, 3072, 4096)


def extreme(rng, n, dim):
    """Mọi thành phần bằng 1 (mã 127) trừ vài chỗ thấp hơn một nấc: các hàng chênh nhau đúng vài đơn vị điểm."""
    v = np.ones((n, dim), np.float32)
    for i in range(n):
        v[i, rng.choice(dim, i % 7 + 1, replace=False)] = 126 / 127
    return v


def pairs(hits):
    return [(h["id"], h["score"]) for h in hits]


class Dims(Base):
    def check(self, dim, vectors, queries, scale):
        """Hỏi từng câu và hỏi cả lô, có và không nới ứng viên."""
        ref = Reference([], scale)
        ids = list(range(len(vectors)))
        ref.upsert(ids, vectors)
        for mode, gpu, budget in MODES:
            with self.subTest(dim=dim, mode=mode):
                col = self.open(f"{mode}-{dim}", gpu, budget).create("t", "kb", dim, scale=scale)
                col.upsert(ids, vectors)
                for refine in (True, False):
                    want = [ref.search(q, 10, refine=refine) for q in queries]
                    self.assertEqual([pairs(col.search(q, 10, refine=refine)) for q in queries], want)
                    self.assertEqual([pairs(h) for h in col.search_many(queries, 10, refine=refine)], want)

    def test_common_dims_match_reference(self):
        for dim in DIMS:
            rng = np.random.default_rng(dim)
            self.check(dim, clustered(rng, 900, dim), clustered(rng, 3, dim), 3.0)

    def test_dims_around_the_unrolled_block_match_reference(self):
        """Phép nhân float64 trên card mở vòng theo khối 8 phần tử: chiều quanh ranh giới khối (và nhỏ hơn một khối) vẫn phải khớp từng bit."""
        for dim in (1, 3, 7, 8, 9, 15, 16, 17):
            rng = np.random.default_rng(dim)
            self.check(dim, clustered(rng, 300, dim), clustered(rng, 3, dim), 3.0)

    def test_scores_above_float32_integer_range_stay_exact(self):
        for dim in (1536, 3072):
            rng = np.random.default_rng(8)
            self.check(dim, extreme(rng, 900, dim), extreme(rng, 8, dim), 1.0)

    def test_parallel_prefetch_changes_no_result(self):
        """Đọc trước vector song song chỉ làm ấm bộ nhớ đệm: kết quả giống hệt khi tắt, và giống bản tham chiếu."""
        rng = np.random.default_rng(3)
        vectors, queries = clustered(rng, 900, 1536), clustered(rng, 4, 1536)
        ref = Reference([], 3.0)
        ref.upsert(list(range(900)), vectors)
        want = [ref.search(q, 10) for q in queries]
        col = self.open("cpu-prefetch").create("t", "kb", 1536, scale=3.0)    # không card: chấm lại đọc từ tệp
        col.upsert(list(range(900)), vectors)
        old = collection_module.PREFETCH_ROWS
        try:
            for threshold in (0, 1, 10 ** 6):
                collection_module.PREFETCH_ROWS = threshold
                self.assertEqual([pairs(col.search(q, 10)) for q in queries], want, threshold)
        finally:
            collection_module.PREFETCH_ROWS = old

    def test_default_segments_shrink_as_vectors_grow(self):
        db = self.open("cpu", segment_rows=1 << 20)
        rows = {dim: db.create("t", f"kb{dim}", dim).seg_rows for dim in (768, 1024, 1536, 3072, 4096)}
        self.assertEqual(rows, {768: 1 << 20, 1024: 1 << 20, 1536: 699050, 3072: 349525, 4096: 1 << 18})

    def test_too_many_dims_is_refused(self):
        with self.assertRaises(BadRequest):
            self.open("cpu").create("t", "kb", max(DIMS) + 1)


if __name__ == "__main__":
    unittest.main()
