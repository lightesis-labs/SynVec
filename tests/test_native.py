"""Đoạn mã máy chọn ứng viên trên CPU (native.select) và các mức tập lệnh, đối chiếu với bản tính thẳng bằng NumPy
int64 viết riêng ở đây (không dùng gì của kernels).

Các ca biên: 0 hàng; số hàng lẻ so với 8 / 16 / khúc 4096 / khoảng chia luồng; số cột không chia hết cho 4; dim không
chia hết cho 4; dim 4096; toàn -128 / -127 / 127 (không bão hoà); hoà ở ngưỡng và mọi hàng bằng điểm nhau; hàng chết,
lọc nhiều cột, lọc hết sạch; hàng bị bỏ thêm ngoài bounds (drop); nhiều câu với bộ lọc và c khác nhau; c lớn hơn số hàng; chỉ mục 1 bit; nhiều luồng gọi
cùng lúc; thư viện dựng từ bản cũ (không có select); mảng sai hình dạng.
"""
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np

from synvec import Database, native
from synvec import kernels as K

LOW, HIGH = -2147483648, 2147483647


def make_codes(rng, words, cap, low=-128, high=128):
    return rng.integers(low, high, (words, cap, 4)).astype(np.int8).view(np.uint32).reshape(words, cap).copy()


def make_queries(rng, words, nq, low=-127, high=128):
    return rng.integers(low, high, (nq, 4 * words)).astype(np.int8).view(np.uint32).reshape(nq, words).copy()


def scores_of(codes, used, query, hamming):
    """Điểm của một câu, tính thẳng từng byte (hoặc từng bit) bằng int64."""
    rows = codes[:, :used].T.copy()                                                  # [hàng, words]
    if hamming:
        return -np.unpackbits((rows ^ query).view(np.uint8), axis=1).sum(axis=1, dtype=np.int64)
    return rows.view(np.int8).astype(np.int64) @ query.view(np.int8).astype(np.int64)


def expected(codes, used, query, cols, bounds, c, hamming, drop=None):
    """(vị trí tăng dần, điểm) của mọi hàng thoả bộ lọc (và không bị drop) có điểm >= điểm lớn thứ c."""
    scores = scores_of(codes, used, query, hamming)
    keep = np.ones(used, bool)
    for col, (lo, hi) in zip(cols, bounds):
        keep &= (col[:used] >= lo) & (col[:used] <= hi)
    if drop is not None:
        keep &= ~drop[:used]
    live = np.flatnonzero(keep)
    if len(live) > c:
        live = live[scores[live] >= np.sort(scores[live])[::-1][c - 1]]
    return live, scores[live]


class NativeCase(unittest.TestCase):
    def setUp(self):
        self.lib = native.load()
        if not native.can_select(self.lib):
            self.skipTest("chưa dựng đoạn mã máy bản mới (python -m synvec build-native)")
        self.addCleanup(native.isa, self.lib, len(native.ISA) - 1)

    def levels(self):
        """Đặt lần lượt từng mức tập lệnh máy này có, trả về tên mức."""
        for limit, name in enumerate(native.ISA):
            if native.isa(self.lib, limit) == limit:
                yield name

    def check(self, codes, used, queries, cols, bounds, c, hamming=False, **kw):
        found = native.select(self.lib, codes, queries, used, cols, bounds, c, hamming, **kw)
        for j, (pos, val) in enumerate(found):
            want_pos, want_val = expected(codes, used, queries[j], cols, bounds[j], c[j], hamming,
                                          None if kw.get("drop") is None else kw["drop"][j])
            np.testing.assert_array_equal(pos, want_pos, err_msg=f"câu {j}")
            np.testing.assert_array_equal(val, want_val, err_msg=f"câu {j}")
            self.assertEqual((pos.dtype, val.dtype), (np.int64, np.int32))
        return found

    def check_scan(self, codes, used, queries, hamming=False):
        out = np.full((len(queries), used), 7, np.int32)
        native.scan(self.lib, codes, queries, out, 0, used, hamming)
        for j, q in enumerate(queries):
            np.testing.assert_array_equal(out[j], scores_of(codes, used, q, hamming), err_msg=f"câu {j}")


def open_filter(ncols, nq):
    b = np.tile(np.array([LOW, HIGH], np.int32), (nq, ncols, 1))
    b[:, 0] = (1, 1)
    return b


class TestSelect(NativeCase):
    # (words, cap, used, số câu)
    SHAPES = [(1, 8, 0, 2), (1, 8, 1, 1), (1, 24, 15, 3), (2, 40, 33, 2), (3, 4200, 4097, 5), (5, 9000, 8191, 1),
              (7, 40000, 39999, 3), (9, 100, 100, 17), (192, 4200, 4113, 2), (1024, 300, 299, 1)]

    def test_matches_reference_at_every_level(self):
        rng = np.random.default_rng(1)
        for words, cap, used, nq in self.SHAPES:
            codes, queries = make_codes(rng, words, cap), make_queries(rng, words, nq)
            cols = np.ones((3, cap), np.int32)
            cols[0] = rng.random(cap) < 0.9                              # hàng chết
            cols[1], cols[2] = rng.integers(0, 10, cap), rng.integers(-5, 5, cap)
            bounds = open_filter(3, nq)
            for j in range(1, nq, 2):                                    # nửa số câu có lọc, mỗi câu một kiểu
                bounds[j, 1], bounds[j, 2] = (0, j % 7), (-j % 4, HIGH)
            c = [int(x) for x in rng.choice([1, 2, 50, 800, 100_000], nq)]
            with self.subTest(shape=(words, cap, used, nq)):
                for isa in self.levels():
                    with self.subTest(isa=isa):
                        self.check(codes, used, queries, cols, bounds, c)
                        self.check_scan(codes, used, queries)

    def test_hamming_at_every_level(self):
        rng = np.random.default_rng(2)
        for words, cap, used, nq in self.SHAPES:
            bits = rng.integers(0, 2 ** 32, (words, cap), dtype=np.uint32)
            queries = rng.integers(0, 2 ** 32, (nq, words), dtype=np.uint32)
            cols = np.ones((1, cap), np.int32)
            with self.subTest(shape=(words, cap, used, nq)):
                for isa in self.levels():
                    with self.subTest(isa=isa):
                        self.check(bits, used, queries, cols, open_filter(1, nq), [50] * nq, hamming=True)
                        self.check_scan(bits, used, queries, hamming=True)

    def test_extreme_bytes_do_not_saturate(self):
        words = K.MAX_DIM // 4
        pattern = np.array([127, -128, -127, 127], np.int8)
        codes = np.full((words, 40), pattern.view(np.uint32)[0], np.uint32)
        codes[:, 1::2] = np.full(1, 0x80808080, np.uint32)                   # toàn -128
        queries = np.stack([np.tile(np.array(p, np.int8), words).view(np.uint32)
                            for p in ([127, -127, -127, 127], [-127, -127, -127, -127], [127, 127, 127, 127])])
        cols = np.ones((1, 40), np.int32)
        for isa in self.levels():
            with self.subTest(isa=isa):
                self.check(codes, 39, queries, cols, open_filter(1, 3), [39] * 3)
                self.check_scan(codes, 39, queries)

    def test_ties_at_threshold(self):
        rng = np.random.default_rng(3)
        same = np.tile(make_codes(rng, 6, 1), (1, 20_000))                   # mọi hàng bằng điểm nhau
        few = np.tile(make_codes(rng, 6, 4), (1, 5000))                      # chỉ 4 mức điểm
        queries = make_queries(rng, 6, 2)
        cols = np.ones((1, 20_000), np.int32)
        cols[0, ::7] = 0
        for codes in (same, few):
            for c in (1, 50, 4999, 5000, 5001, 20_000):
                with self.subTest(c=c):
                    self.check(codes, 20_000, queries, cols, open_filter(1, 2), [c, c], span=6000)

    def test_everything_filtered_out(self):
        rng = np.random.default_rng(4)
        codes, queries = make_codes(rng, 5, 9000), make_queries(rng, 5, 3)
        cols = np.ones((2, 9000), np.int32)
        cols[1] = np.arange(9000)
        bounds = open_filter(2, 3)
        bounds[0, 1], bounds[1, 1], bounds[2, 1] = (10_000, HIGH), (8999, 8999), (LOW, -1)
        found = self.check(codes, 9000, queries, cols, bounds, [50] * 3, span=1000)
        self.assertEqual([len(p) for p, _ in found], [0, 1, 0])

    def test_dropped_rows(self):
        rng = np.random.default_rng(8)
        codes, queries = make_codes(rng, 8, 10_000, -3, 4), make_queries(rng, 8, 4, -3, 4)
        cols = np.ones((2, 10_000), np.int32)
        cols[1] = rng.integers(0, 10, 10_000)
        bounds = open_filter(2, 4)
        bounds[:, 1] = (0, 6)                                                     # drop cộng thêm vào bounds
        drop = [None, rng.random(10_000) < 0.5, np.ones(10_000, bool), np.zeros(10_000, bool)]
        for isa in self.levels():
            with self.subTest(isa=isa):
                for span in (10_000, 4095):
                    found = self.check(codes, 9_999, queries, cols, bounds, [50] * 4, drop=drop, span=span)
                    self.assertEqual(len(found[2][0]), 0)
        for bad in (drop[:3], [None, drop[1][:100], None, None], [None, drop[1].astype(np.uint8), None, None]):
            with self.assertRaises(ValueError):
                native.select(self.lib, codes, queries, 10_000, cols, bounds, [50] * 4, drop=bad)

    def test_result_does_not_depend_on_split(self):
        rng = np.random.default_rng(5)
        codes, queries = make_codes(rng, 8, 100_000, -3, 4), make_queries(rng, 8, 3, -3, 4)   # nhiều hàng hoà
        cols = np.ones((1, 100_000), np.int32)
        bounds, c = open_filter(1, 3), [50, 800, 7]
        with ThreadPoolExecutor(8) as pool:
            for span, run in ((100_000, map), (1, map), (4095, map), (4097, pool.map), (32768, pool.map)):
                used = 3000 if span == 1 else 100_000
                with self.subTest(span=span):
                    self.check(codes, used, queries, cols, bounds, c, span=span, run=run)

    def test_concurrent_calls(self):
        rng = np.random.default_rng(6)
        codes = make_codes(rng, 16, 50_000)
        cols = np.ones((1, 50_000), np.int32)
        asks = [make_queries(np.random.default_rng(i), 16, 2) for i in range(8)]
        want = [native.select(self.lib, codes, q, 50_000, cols, open_filter(1, 2), [100, 100]) for q in asks]
        errors = []
        with ThreadPoolExecutor(8) as pool:
            def client(i):
                try:
                    for _ in range(10):
                        got = native.select(self.lib, codes, asks[i], 50_000, cols, open_filter(1, 2), [100, 100],
                                            run=pool.map, span=4096) if i % 2 else native.select(
                            self.lib, codes, asks[i], 50_000, cols, open_filter(1, 2), [100, 100])
                        for (p, v), (wp, wv) in zip(got, want[i]):
                            np.testing.assert_array_equal(p, wp)
                            np.testing.assert_array_equal(v, wv)
                except BaseException as e:          # lỗi trong luồng phụ phải làm hỏng ca kiểm thử
                    errors.append(e)

            threads = [threading.Thread(target=client, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(errors, [])

    def test_wrong_shapes_refused(self):
        codes, q = np.zeros((4, 16), np.uint32), np.zeros((1, 4), np.uint32)
        cols, b = np.ones((1, 16), np.int32), open_filter(1, 1)
        for bad in ((codes, q[:, :3], 16, cols, b, [1]), (codes, q, 17, cols, b, [1]), (codes.T, q, 4, cols, b, [1]),
                    (codes, q, 16, cols[:, :8], b, [1]), (codes, q, 16, cols.astype(np.int64), b, [1]),
                    (codes, q, 16, cols, b[:, :0], [1]), (codes, q, 16, cols, b, [0]), (codes, q, 16, cols, b, [1, 1])):
            with self.assertRaises(ValueError):
                native.select(self.lib, *bad)


@unittest.skipUnless(hasattr(K, "cpu_candidates"), "kernels chưa dùng đường chọn ứng viên")
class TestSearchPaths(unittest.TestCase):
    """Cùng một bộ sưu tập: đoạn mã máy, thư viện cũ (chỉ có scan) và NumPy cho kết quả giống từng bit."""

    def test_native_old_and_numpy_agree(self):
        lib = native.load()
        if not native.can_select(lib):
            self.skipTest("chưa dựng đoạn mã máy bản mới")

        class Old:                                  # thư viện dựng từ bản trước: chỉ có synvec_scan
            synvec_scan = lib.synvec_scan

        rng = np.random.default_rng(7)
        vec = rng.standard_normal((3000, 30)).astype(np.float32)        # dim không chia hết cho 4
        vec[1000:1500] = vec[0]                                          # một khối vector trùng nhau
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(tmp, gpu=None, snapshot_every_s=0, segment_rows=1024)
            col = db.create("t", "c", 30, ["g"])
            col.upsert(range(3000), vec, [dict(g=i % 5) for i in range(3000)])
            col.delete(list(range(0, 3000, 11)))
            asks = [dict(q=vec[0], k=10), dict(q=vec[7], k=1000), dict(q=vec[9], k=20, flt={"g": [1, 2]}),
                    dict(q=vec[3], k=5, coarse=40), dict(q=vec[4], k=10, refine=False),
                    dict(q=vec[5], k=20, flt={"$not": {"g": 2}}), dict(q=vec[0], k=600, exclude_ids=[1, 1001, 1002]),
                    dict(q=vec[6], k=30, flt={"$or": [{"g": 1}, {"g": 3}]}, exclude_ids=list(range(0, 300, 2))),
                    dict(q=vec[8], k=10, coarse=40, flt={"$not": {"g": 0}})]

            def run():
                return [col.search(**a) for a in asks] + [col.search_many(vec[:20], k=7)]

            fast = run()
            for name, other in (("thư viện cũ", Old()), ("NumPy", None)):
                with self.subTest(name), mock.patch.object(native, "_lib", other):
                    self.assertEqual(run(), fast)
            db.close()


if __name__ == "__main__":
    unittest.main()
