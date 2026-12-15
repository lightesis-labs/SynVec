"""Bộ gộp việc (batching.Combiner) với phần chốt chạy ngoài khoá, và mã 1 bit của câu hỏi. Không cần card."""
import threading
import time
import unittest

import numpy as np

from unittest import mock

from synvec import collection as C
from synvec import kernels as K
from synvec.batching import Combiner, Job


class Item(Job):
    def __init__(self, n):
        self.n = n
        self.out = None


class TestCombinerAfter(unittest.TestCase):
    def make(self, limit=4, boom=None):
        lock = threading.Lock()
        seen = {"batches": [], "in_lock_after": 0}

        def handle(batch):
            seen["batches"].append(len(batch))
            time.sleep(0.002)
            for j in batch:
                j.out = j.n * 2

        def after(j):
            if lock.locked():                  # phần chốt phải chạy ngoài khoá chung
                seen["in_lock_after"] += 1
            if boom is not None and j.n == boom:
                raise ValueError("hỏng ở phần chốt")
            j.out += 1

        return Combiner(lock, handle, limit, after), seen

    def test_many_threads_all_answered(self):
        c, seen = self.make()
        results, errors = {}, []

        def work(i):
            try:
                jobs = [Item(i * 10 + k) for k in range(3)]
                c.submit(jobs)
                results[i] = [j.out for j in jobs]
            except Exception as e:                  # noqa: BLE001
                errors.append(e)

        ts = [threading.Thread(target=work, args=(i,)) for i in range(24)]
        [t.start() for t in ts]
        [t.join(20) for t in ts]
        self.assertFalse(errors)
        self.assertEqual(results, {i: [(i * 10 + k) * 2 + 1 for k in range(3)] for i in range(24)})
        self.assertEqual(seen["in_lock_after"], 0)
        self.assertTrue(all(b <= 4 for b in seen["batches"]))
        self.assertTrue(all(b > 0 for b in seen["batches"]), "không có lượt rỗng (không quay vòng chờ)")

    def test_error_in_after_goes_to_that_job_only(self):
        c, _ = self.make(limit=8, boom=5)
        bad, good = Item(5), Item(6)
        with self.assertRaises(ValueError):
            c.submit([bad])
        c.submit([good])
        self.assertEqual(good.out, 13)

    def test_handle_error_reaches_every_caller_in_batch(self):
        lock = threading.Lock()

        def handle(batch):
            raise RuntimeError("card lỗi")

        c = Combiner(lock, handle, 4, lambda j: None)
        with self.assertRaises(RuntimeError):
            c.submit([Item(1), Item(2)])
        self.assertFalse(c.busy)

    def test_without_after_still_works(self):
        c = Combiner(threading.Lock(), lambda b: [setattr(j, "out", 7) for j in b], 4)
        job = Item(1)
        c.submit([job])
        self.assertEqual(job.out, 7)


class TestBatchSize(unittest.TestCase):
    def test_short_queue_takes_half_long_queue_takes_all(self):
        c = Combiner(threading.Lock(), lambda b: None, 16)
        want = {1: 1, 5: 5, 8: 8, 12: 8, 13: 13, 16: 16, 40: 16}
        self.assertEqual({q: c._size(q) for q in want}, want)
        self.assertEqual(Combiner(threading.Lock(), lambda b: None, 1)._size(5), 1)


class TestQueryBits(unittest.TestCase):
    def test_same_as_pack_bits(self):
        rng = np.random.default_rng(1)
        for words in (8, 13, 24, 192, 200):
            for _ in range(20):
                q = rng.integers(-127, 128, 4 * words).astype(np.int32)
                want = K.pack_bits(q.astype(np.int8).view(np.uint32)[:, None])[:, 0]
                got = K.query_bits(q)
                self.assertEqual(got.dtype, want.dtype)
                np.testing.assert_array_equal(got, want)


class TestPrefetchOnlyWhenCold(unittest.TestCase):
    """Đọc trước bằng nhiều luồng chỉ khi hàng cần nằm dưới đĩa; đã nằm trong bộ nhớ đệm thì bỏ qua (đỡ giành GIL)."""

    def setUp(self):
        import tempfile
        self.dir = tempfile.TemporaryDirectory()
        self.path = f"{self.dir.name}/v.f32"
        np.arange(64 * 8, dtype=np.float32).tofile(self.path)
        self.wanted = [(self.path, 8, np.arange(0, 64, 2))]

    def tearDown(self):
        self.dir.cleanup()

    def test_resident_rows_skip_the_pool(self):
        with mock.patch.object(C, "_read_rows") as pool:
            C.prefetch_rows(self.wanted)
        pool.assert_not_called()

    def test_cold_rows_use_the_pool(self):
        with mock.patch.object(C, "_read_ns", return_value=10 * C.COLD_READ_NS), \
                mock.patch.object(C, "_read_rows") as pool:
            C.prefetch_rows(self.wanted)
        self.assertGreater(pool.call_count, 0)

    def test_one_slow_probe_is_enough(self):
        speeds = iter([1, 1, 10 * C.COLD_READ_NS])
        wanted = self.wanted * 3
        with mock.patch.object(C, "_read_ns", side_effect=lambda *a: next(speeds)), \
                mock.patch.object(C, "_read_rows") as pool:
            C.prefetch_rows(wanted)
        self.assertGreater(pool.call_count, 0)


if __name__ == "__main__":
    unittest.main()
