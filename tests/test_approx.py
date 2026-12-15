"""Đoạn mã máy quét trên CPU (phải giống NumPy từng số) và hai cách tìm gần đúng tự chọn: chỉ mục 1 bit (coarse),
gom cụm (probe). Không chọn gì thì kết quả phải y như cũ; đã chọn thì card, chép tạm và CPU vẫn phải giống hệt nhau và
giống bản tham chiếu độc lập viết ngay trong tệp này."""
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from test_core import COLS, DIM, GPU, MODES, SCALE, Base, answers, clustered, ref_answers, run, workload
from reference import Reference, exact_scores, quantize
from synvec import BadRequest, clusters, native
from synvec import kernels as K
from synvec.text import TextSearch


def words_of(rng, words, cap, m):
    codes = rng.integers(-127, 128, (words, cap, 4)).astype(np.int8).view(np.uint32).reshape(words, cap).copy()
    return codes, rng.integers(-127, 128, (m, 4 * words)).astype(np.int32)


class TestNative(unittest.TestCase):
    SHAPES = [(1, 8, 1, 1), (1, 16, 9, 3), (3, 64, 37, 5), (7, 2100, 2049, 1), (16, 5000, 4999, 2),
              (192, 4200, 4101, 2), (1024, 300, 299, 1), (5, 64, 0, 2)]

    def setUp(self):
        if native.load() is None:
            self.skipTest("chưa dựng đoạn mã máy (python -m synvec build-native)")

    def test_dot_matches_numpy(self):
        rng = np.random.default_rng(3)
        for words, cap, used, m in self.SHAPES:
            codes, q = words_of(rng, words, cap, m)
            with self.subTest(shape=(words, cap, used, m)):
                np.testing.assert_array_equal(K.cpu_scores(codes, used, q), K.numpy_scores(codes, used, q))

    def test_extreme_values_do_not_saturate(self):
        pattern = np.array([127, -127, 127, -127], np.int8)
        codes = np.full((K.MAX_DIM // 4, 24), pattern.view(np.uint32)[0], np.uint32)
        for q, want in ((np.tile(pattern, K.MAX_DIM // 4), 127 * 127 * K.MAX_DIM),
                        (-np.tile(pattern, K.MAX_DIM // 4), -127 * 127 * K.MAX_DIM)):
            got = K.cpu_scores(codes, 23, q.astype(np.int32)[None])
            self.assertEqual(set(got.ravel().tolist()), {want})

    def test_hamming_matches_numpy(self):
        rng = np.random.default_rng(4)
        for words, cap, used, m in self.SHAPES:
            bits = rng.integers(0, 2 ** 32, (words, cap), dtype=np.uint32)
            q = rng.integers(0, 2 ** 32, (m, words), dtype=np.uint32)
            with self.subTest(shape=(words, cap, used, m)):
                fast = K.cpu_hamming(bits, used, q)
                with mock.patch.object(native, "_lib", None):
                    slow = K.cpu_hamming(bits, used, q)
                np.testing.assert_array_equal(fast, slow)

    def test_scan_refuses_wrong_shapes(self):
        codes = np.zeros((4, 16), np.uint32)
        out = np.zeros((1, 16), np.int32)
        for bad in ((codes, np.zeros((1, 3), np.uint32), out, 0, 16), (codes, np.zeros((1, 4), np.uint32), out, 0, 17),
                    (codes.T, np.zeros((1, 4), np.uint32), out, 0, 4)):
            with self.assertRaises(ValueError):
                native.scan(native.load(), *bad, False)


class TestNativeLoading(unittest.TestCase):
    def test_broken_default_library_falls_back_and_named_one_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            junk = Path(tmp) / "hong.bin"
            junk.write_bytes(b"not a library")
            env = {k: v for k, v in os.environ.items() if k != "SYNVEC_NATIVE_LIBRARY"}
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(native, "_lib", False), \
                    mock.patch.object(native, "LIBRARY", junk):
                self.assertIsNone(native.load())
                codes, q = words_of(np.random.default_rng(0), 2, 16, 1)
                np.testing.assert_array_equal(K.cpu_scores(codes, 16, q), K.numpy_scores(codes, 16, q))
            with mock.patch.dict(os.environ, dict(SYNVEC_NATIVE_LIBRARY=str(junk))), \
                    mock.patch.object(native, "_lib", False):
                with self.assertRaises(OSError):
                    native.load()

    def test_pack_bits(self):
        rng = np.random.default_rng(5)
        for dim in (1, 4, 31, 32, 33, 100, 769):
            words = -(-dim // 4)
            raw = np.zeros((50, 4 * words), np.int8)
            raw[:, :dim] = rng.integers(-127, 128, (50, dim))
            raw[0, :dim], raw[1, :dim], raw[2, :dim] = 0, 1, -1
            got = K.pack_bits(np.ascontiguousarray(raw.view(np.uint32).T))
            want = np.packbits(raw > 0, axis=1, bitorder="little")
            want = np.pad(want, ((0, 0), (0, 4 * len(got) - want.shape[1]))).view(np.uint32).T
            np.testing.assert_array_equal(got, want, err_msg=str(dim))


def brute(ref, q, k, flt, keep=lambda vec: True, coarse=None):
    """Tìm gần đúng theo định nghĩa: chỉ các hàng `keep` (cụm được chọn); coarse: xếp (số bit khác, id), lấy
    max(coarse, k) hàng đầu rồi chấm lại float64."""
    part = Reference(ref.columns, ref.scale)
    part.rows = {rid: row for rid, row in ref.rows.items() if keep(row[0])}
    if coarse is None:
        return part.search(q, k, flt)
    ids = []
    for rid, (_, c) in part.rows.items():
        ranges = ((c[n], r if isinstance(r, (list, tuple)) else (r, r)) for n, r in (flt or {}).items())
        if all(lo <= x <= hi for x, (lo, hi) in ranges):
            ids.append(rid)
    if not ids:
        return []
    ids = np.array(ids, np.int64)
    vec = np.stack([part.rows[i][0] for i in ids])
    distance = ((quantize(vec, ref.scale) > 0) != (quantize(q, ref.scale) > 0)).sum(axis=1)
    order = np.lexsort((ids, distance))[:max(coarse, k)]
    score = exact_scores(vec[order], q)
    top = np.lexsort((ids[order], -score))[:k]
    return [(int(ids[order][t]), float(score[t])) for t in top]


def probed_by(col, q, probe):
    """Hàm cho brute(): vector này thuộc một trong `probe` cụm gần q nhất (tính lại từ tâm cụm đã lưu)."""
    centroids, group = col.clusters[1], col.clusters[2]
    order = np.lexsort((np.arange(len(centroids)), -(centroids @ q)))[:probe]
    chosen = set(group[order].tolist())                       # probe quét cả đoạn của cụm được chọn
    return lambda vec: int(group[np.argmax(centroids @ vec)]) in chosen


def pairs(hits):
    return [(h["id"], h["score"]) for h in hits]


class TestCoarse(Base):
    def check(self, col, ref, queries, filters, coarse=(1, 40, 300)):
        got, want = [], []
        for q in queries[:4]:
            for f in filters:
                for n in coarse:
                    for k in (1, 10, 60):
                        got.append(pairs(col.search(q, k, f, coarse=n)))
                        want.append(brute(ref, q, k, f, coarse=n))
        self.assertSame(got, want)

    def test_every_mode_matches_the_definition(self):
        ops, queries, filters = workload()
        for mode, gpu, budget in MODES:
            with self.subTest(mode=mode):
                db = self.open(mode, gpu, budget)
                col = db.create("t", "c", DIM, COLS, scale=SCALE)
                ref = Reference(COLS, SCALE)
                run(col, ref, ops)
                self.check(col, ref, queries, filters)
                # nhiều câu gộp một lượt, kèm câu chính xác xen vào, không ảnh hưởng nhau
                batched = [pairs(h) for h in col.search_many(queries, 10, coarse=40)]
                self.assertSame(batched, [brute(ref, q, 10, None, coarse=40) for q in queries])
                self.assertSame(answers(col, queries[:2], filters), ref_answers(ref, queries[:2], filters))
                # lấy hết số hàng làm ứng viên thì bằng tìm vét cạn float
                full = pairs(col.search(queries[0], 10, coarse=10 ** 9))
                self.assertSame([full], [brute(ref, queries[0], 10, None, coarse=len(ref.rows))])
                # ghi, xoá, đoạn nới lớn sau khi chỉ mục 1 bit đã dựng
                more = clustered(np.random.default_rng(7), 900)
                for target in (col, ref):
                    target.upsert(list(range(100, 1000)), more, None)
                    target.delete(list(range(0, 3500, 9)))
                self.check(col, ref, queries, filters[:3])
                col.compact()
                self.check(col, ref, queries, filters[:3])
                col = self.reopen(db, mode, gpu=gpu, budget=budget).get("t", "c")
                self.check(col, ref, queries, filters[:3], coarse=(40,))

    def test_growing_segment_keeps_bits(self):
        rng = np.random.default_rng(8)
        v, q = clustered(rng, 2000), clustered(rng, 1)[0]
        for mode, gpu, budget in MODES:
            with self.subTest(mode=mode):
                col = self.open(mode, gpu, budget, segment_rows=4096).create("t", "c", DIM, COLS, scale=SCALE)
                ref = Reference(COLS, SCALE)
                for lo in range(0, 2000, 250):             # đoạn 256 -> 512 -> ... nới dần
                    for target in (col, ref):
                        target.upsert(list(range(lo, lo + 250)), v[lo:lo + 250], None)
                    self.assertSame([pairs(col.search(q, 10, coarse=50))], [brute(ref, q, 10, None, coarse=50)])

    def test_bad_values_and_empty_collection(self):
        col = self.open("cpu").create("t", "c", DIM, COLS, scale=SCALE)
        q = np.ones(DIM, np.float32)
        self.assertEqual(col.search(q, 5, coarse=10), [])
        self.assertEqual(col.search_many([], 5, coarse=10), [])
        for name in ("coarse", "probe"):
            for bad in (0, -1, 1.5, True, "5", [1]):
                with self.subTest(name=name, bad=bad), self.assertRaises(BadRequest):
                    col.search(q, 5, **{name: bad})
        with self.assertRaises(BadRequest):
            col.search(q, 5, probe=1)                       # chưa gom cụm
        col.upsert([1], q[None])
        self.assertEqual([h["id"] for h in col.search(q, 5, coarse=1)], [1])
        self.assertEqual(col.search(q, 0, coarse=1), [])
        col.delete([1])
        self.assertEqual(col.search(q, 5, coarse=1), [])

    @unittest.skipIf(GPU is None, "cần card")
    def test_card_that_only_fits_the_bit_index(self):
        ops, queries, filters = workload()
        db = self.open("gpu", GPU, None)
        col = db.create("t", "c", DIM, COLS, scale=SCALE)
        ref = Reference(COLS, SCALE)
        run(col, ref, ops)
        codes = sum(s.placed_bytes for s in col.segments)
        for seg in col.segments:
            db.unplace(seg)
        db.budget = codes // 2                             # chỉ một phần chỉ mục 8 bit vừa card
        for seg in col.segments:
            db.place(seg)
        self.assertLess(col.info()["resident_segments"], len(col.segments))
        self.check(col, ref, queries, filters, coarse=(40,))
        self.assertGreater(col.info()["resident_bit_segments"], 0)
        self.assertLessEqual(db.gpu_used, db.budget)
        for _ in range(3):                                  # câu chính xác sau đó vẫn đúng và lấy lại được chỗ
            self.assertSame(answers(col, queries, filters), ref_answers(ref, queries, filters))
        self.check(col, ref, queries, filters, coarse=(40,))
        self.assertLessEqual(db.gpu_used, db.budget)
        db.drop("t", "c")
        self.assertEqual(db.gpu_used, 0)


class TestMergeLimit(unittest.TestCase):
    """_merge(limit) chỉ bỏ hàng chắc chắn nằm ngoài `limit` hàng đầu: phần giữ lại cùng thứ tự với gộp đầy đủ."""

    def parts(self, rng, sizes, levels):
        out, base = [], 0
        for n in sizes:
            val = rng.integers(0, levels, n).astype(np.int32)
            ids = np.arange(base, base + n, dtype=np.int64)
            out.append((np.arange(n), val, ids, np.full(n, len(out), np.int32), rng.random(n)))
            base += n
        return out

    def test_prefix_of_full_merge(self):
        from synvec.collection import Collection
        rng = np.random.default_rng(5)
        for levels in (3, 50, 10 ** 6):                    # nhiều hàng hoà điểm ... hầu như không hoà
            part = self.parts(rng, [40, 0, 7, 120, 1], levels)
            full = Collection._merge(part)
            for limit in (1, 5, 40, 167, 168, 1000):
                cut = Collection._merge(part, limit)
                for a, b in zip(full, cut):
                    np.testing.assert_array_equal(a[:min(limit, len(a))], b[:min(limit, len(b))])
                self.assertGreaterEqual(len(cut[0]), min(limit, len(full[0])))

    def test_empty(self):
        from synvec.collection import Collection
        self.assertEqual(len(Collection._merge([], 5)[0]), 0)


class TestClusters(Base):
    def build(self, mode, gpu, budget, ops, n=8, groups=None):
        db = self.open(mode, gpu, budget)
        col = db.create("t", "c", DIM, COLS, scale=SCALE)
        ref = Reference(COLS, SCALE)
        run(col, ref, ops)
        self.assertEqual(col.build_clusters(n, groups)["clusters"], n)
        return db, col, ref

    def check(self, col, ref, queries, filters):
        self.assertSame(answers(col, queries[:3], filters), ref_answers(ref, queries[:3], filters))
        n = col.info()["clusters"]
        for probe in (1, 3, n, n + 5):
            got, want = [], []
            for q in queries[:4]:
                for f in filters[:3]:
                    for coarse in (None, 60):
                        got.append(pairs(col.search(q, 10, f, probe=probe, coarse=coarse)))
                        want.append(brute(ref, q, 10, f, probed_by(col, q, probe), coarse))
            self.assertSame(got, want)
        batched = [pairs(h) for h in col.search_many(queries, 10, probe=2)]
        self.assertSame(batched, [brute(ref, q, 10, None, probed_by(col, q, 2)) for q in queries])

    def test_groups_share_segments(self):
        ops, queries, filters = workload()
        for mode, gpu, budget in MODES:
            with self.subTest(mode=mode):
                db, col, ref = self.build(mode, gpu, budget, ops, groups=3)
                parts = {s.part for s in col.segments if s.used}
                self.assertLessEqual(len(parts), 3)
                self.assertLess(len(parts), col.info()["clusters"])
                self.check(col, ref, queries, filters)
                col = self.reopen(db, mode, gpu=gpu, budget=budget).get("t", "c")
                self.assertEqual(col.recovery["method"], "snapshot")
                self.check(col, ref, queries, filters)
                col.build_clusters(8, groups=8)               # đủ đoạn như cụm: mỗi cụm một đoạn
                self.check(col, ref, queries, filters)
        col = col.db.create("t", "bad", DIM, COLS, scale=SCALE)
        run(col, Reference(COLS, SCALE), ops)
        for bad in (0, -2, 1.5, True, "3", 10 ** 6):
            with self.subTest(bad=bad), self.assertRaises(BadRequest):
                col.build_clusters(4, bad)

    def test_every_mode_and_life_cycle(self):
        ops, queries, filters = workload()
        for mode, gpu, budget in MODES:
            with self.subTest(mode=mode):
                db, col, ref = self.build(mode, gpu, budget, ops)
                self.check(col, ref, queries, filters)
                more = clustered(np.random.default_rng(9), 900)
                for target in (col, ref):                    # hàng mới vào cụm, đoạn đầy thì mở đoạn mới
                    target.upsert(list(range(3300, 4200)), more, None)
                    target.delete(list(range(0, 3500, 11)))
                self.assertTrue(all(s.part is not None for s in col.segments))
                self.check(col, ref, queries, filters)
                col = self.reopen(db, mode, gpu=gpu, budget=budget).get("t", "c")
                self.assertEqual((col.recovery["method"], col.info()["clusters"]), ("snapshot", 8))
                self.check(col, ref, queries, filters)
                col.compact()
                self.check(col, ref, queries, filters)
                col.build_clusters(3)                        # gom lại với số cụm khác
                self.check(col, ref, queries, filters)
                self.assertEqual(col.build_clusters(0)["clusters"], 0)
                self.assertEqual({s.part for s in col.segments}, {None})
                self.assertSame(answers(col, queries[:3], filters), ref_answers(ref, queries[:3], filters))
                with self.assertRaises(BadRequest):
                    col.search(queries[0], 5, probe=2)

    def test_snapshot_from_before_clustering_is_rejected(self):
        ops, queries, filters = workload()
        db = self.open("cpu")
        col = db.create("t", "c", DIM, COLS, scale=SCALE)
        ref = Reference(COLS, SCALE)
        run(col, ref, ops)
        col.snapshot()
        path = self.tmp / "cpu" / "t" / "c" / "snapshot.bin"
        old = path.read_bytes()
        col.build_clusters(5)
        db.close()
        self.dbs.remove(db)
        path.write_bytes(old)                                # như thể sập trước khi kịp ghi ảnh chụp mới
        col = self.open("cpu").get("t", "c")
        self.assertEqual(col.recovery["method"], "rebuild")
        self.check(col, ref, queries, filters)

    def test_failed_regroup_leaves_every_row_searchable(self):
        ops, queries, filters = workload()
        db, col, ref = self.build("cpu", None, None, ops)
        with mock.patch.object(col, "_build_generation", side_effect=OSError("đĩa đầy")):
            with self.assertRaises(OSError):
                col.build_clusters(4)
        self.assertSame(answers(col, queries[:3], filters), ref_answers(ref, queries[:3], filters))
        self.assertSame([pairs(col.search(q, 10, probe=1)) for q in queries],     # đoạn chưa xếp lại: vẫn quét
                        [ref.search(q, 10) for q in queries])
        col.compact()
        self.check(col, ref, queries, filters)

    def test_writes_while_clustering(self):
        ops, queries, filters = workload()
        for mode, gpu, budget in MODES[:2]:
            with self.subTest(mode=mode):
                db = self.open(mode, gpu, budget)
                col = db.create("t", "c", DIM, COLS, scale=SCALE)
                ref = Reference(COLS, SCALE)
                run(col, ref, ops)
                rng = np.random.default_rng(10)
                batches = [(rng.choice(4000, 50, replace=False).tolist(), clustered(rng, 50)) for _ in range(20)]
                errors = []

                def write():
                    try:
                        for ids, vecs in batches:
                            col.upsert(ids, vecs)
                            col.delete(ids[:5])
                            col.search(queries[0], 5, coarse=20)
                    except BaseException as e:
                        errors.append(e)

                writer = threading.Thread(target=write)
                writer.start()
                for n in (8, 4, 8):
                    col.build_clusters(n)
                writer.join()
                self.assertEqual(errors, [])
                for ids, vecs in batches:
                    ref.upsert(ids, vecs)
                    ref.delete(ids[:5])
                self.check(col, ref, queries, filters)

    def test_refused_and_degenerate(self):
        db = self.open("cpu")
        col = db.create("t", "c", DIM, COLS, scale=SCALE)
        with self.assertRaises(BadRequest):
            col.build_clusters()                              # trống
        self.assertEqual(col.build_clusters(0), dict(clusters=0, rows=0))
        for bad in (-1, 1.5, True, "3", 10 ** 6):
            with self.subTest(bad=bad), self.assertRaises(BadRequest):
                col.build_clusters(bad)
        same = np.tile(np.ones(DIM, np.float32), (6, 1))
        same[0] = 0                                           # một vector toàn 0, năm vector trùng nhau
        col.upsert(list(range(6)), same)
        self.assertEqual(col.build_clusters(100)["clusters"], 2)        # tâm trùng bị bỏ
        self.assertEqual([h["id"] for h in col.search(same[1], 10)], [1, 2, 3, 4, 5, 0])
        self.assertEqual([h["id"] for h in col.search(same[1], 3, probe=1)], [1, 2, 3])
        one = db.create("t", "one", DIM, COLS, scale=SCALE)
        one.upsert([7], same[1:2])
        self.assertEqual(one.build_clusters()["clusters"], 1)
        self.assertEqual([h["id"] for h in one.search(same[1], 3, probe=1)], [7])
        parted = db.create("t", "parted", DIM, COLS, scale=SCALE, partition_by="g")
        parted.upsert([1], same[1:2])
        with self.assertRaises(BadRequest):
            parted.build_clusters(2)

    def test_identical_vectors_stay_in_one_cluster(self):
        rng = np.random.default_rng(11)
        vecs = clustered(rng, 3000)
        vecs[::5] = vecs[0]                                   # 600 hàng trùng nhau, rải khắp các lô
        db = self.open("cpu")
        col = db.create("t", "c", DIM, COLS, scale=SCALE)
        col.upsert(list(range(3000)), vecs)
        col.build_clusters(64)
        centroids = col.clusters[1]
        self.assertEqual(int((centroids @ centroids.T > 1 - 1e-5).sum()), len(centroids))

        labels = clusters.assign(vecs, centroids)
        self.assertEqual(len(set(labels[::5].tolist())), 1)
        for size in (1, 7, 1000):                             # gán không phụ thuộc cách chia lô
            again = np.concatenate([clusters.assign(vecs[lo:lo + size], centroids) for lo in range(0, 700, size)])
            np.testing.assert_array_equal(again[:700], labels[:700])
        before = [pairs(col.search(vecs[i], 10, probe=1)) for i in range(0, 100, 5)]
        col.compact()
        for i in range(0, 3000, 3):
            col.upsert([i], vecs[i:i + 1])
        self.assertSame([pairs(col.search(vecs[i], 10, probe=1)) for i in range(0, 100, 5)], before)

    def test_equidistant_vectors_do_not_depend_on_the_batch(self):
        rng = np.random.default_rng(12)
        centroids = clusters.unit(rng.standard_normal((5, DIM)))
        centroids[3] = centroids[1]                           # hoà tuyệt đối: lấy số nhỏ hơn
        vecs = np.tile(centroids[1], (5000, 1)) * rng.uniform(0.1, 100, (5000, 1)).astype(np.float32)
        self.assertEqual(set(clusters.assign(vecs, centroids).tolist()), {1})
        self.assertEqual(clusters.nearest(vecs[0], centroids, 1), frozenset({1}))

    def test_empty_batch_and_keyword_only_refuse_bad_options(self):
        db = self.open("cpu")
        col = db.create("t", "c", DIM, COLS, scale=SCALE)
        col.upsert([1], np.ones((1, DIM), np.float32), None)
        for options in (dict(probe=-1), dict(coarse="x"), dict(probe=2)):
            with self.subTest(options=options), self.assertRaises(BadRequest):
                col.search_many([], 5, **options)
        self.assertEqual(col.search_many([], 5, coarse=3), [])
        text = TextSearch(db)
        for options in (dict(coarse=-5), dict(probe="x"), dict(coarse=5)):
            with self.subTest(options=options), self.assertRaises(BadRequest):
                text.keyword_search(col, "x", **options)

    @unittest.skipIf(GPU is None, "cần card")
    def test_many_segments_share_a_bounded_set_of_card_buffers(self):
        ops, queries, filters = workload()
        with mock.patch.object(K, "SLOTS", 3):
            for mode, gpu, budget in (("gpu", GPU, None), ("tight", GPU, 1)):
                with self.subTest(mode=mode):
                    db, col, ref = self.build(mode, gpu, budget, ops)
                    self.assertGreater(len(col.segments), 3)
                    self.check(col, ref, queries, filters)
                    slots = [n for n in db.kern.bufs if n.startswith("res")]
                    self.assertLessEqual(len(slots), 3)

    def test_backup_and_restore_keep_clusters(self):
        ops, queries, filters = workload()
        db, col, ref = self.build("cpu", None, None, ops)
        db.backup("t", "c", self.tmp / "bk")
        other = self.open("restored")
        col = other.restore("t", "c", self.tmp / "bk")
        self.assertEqual(col.info()["clusters"], 8)
        self.check(col, ref, queries, filters)


if __name__ == "__main__":
    unittest.main()
