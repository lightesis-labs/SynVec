"""Nhân chấm điểm tensor core (tensor.py) cho đúng từng bit điểm của nhân dot4 / NumPy, và tự kiểm biên.

Chạy: python -m unittest discover -s tests -p test_tensor.py   (cần card sm_80 trở lên; không có thì bỏ qua)."""
import ctypes as C
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from synvec import kernels as K  # noqa: E402
from synvec import tensor  # noqa: E402

GPU = None if os.environ.get("SYNVEC_TEST_GPU", "0") == "none" else int(os.environ.get("SYNVEC_TEST_GPU", "0"))


def open_card():
    if GPU is None:
        return None
    try:
        from synbit.cuda import Gpu
        gpu = Gpu()
    except Exception:
        return None
    return gpu if int(gpu.arch.removeprefix("compute_")) >= tensor.MIN_ARCH else None


@unittest.skipIf(open_card() is None, "không có card sm_80 trở lên")
class TestTensorScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpu = open_card()
        cls.status = cls.gpu.alloc(4)
        cls.fn = {w: cls.gpu.load_ptx(tensor.source(w), f"mmascore{w}") for w in K.WIDTHS}

    def launch(self, w, m, words, pitch, used, ncols, filt, seed, shrink=None):
        rng = np.random.default_rng(seed)
        codes = rng.integers(-127, 128, (pitch, words * 4), dtype=np.int8)
        q = rng.integers(-127, 128, (m, words * 4), dtype=np.int8)
        cols = rng.integers(0, 10, (ncols, pitch)).astype(np.int32)
        bounds = np.zeros((w, ncols, 2), np.int32)
        for j in range(w):
            for c in range(ncols):
                lo = int(rng.integers(0, 6)) if filt else -100
                bounds[j, c] = (lo, lo + int(rng.integers(0, 6)) if filt else 100)
        if filt and m > 1:
            bounds[1, 0] = (50, 60)                                    # câu 1 bị loại hết
        want = (codes[:used].astype(np.int64) @ q.T.astype(np.int64)).T.astype(np.int32)
        for j in range(m):
            bad = np.zeros(used, bool)
            for c in range(ncols):
                bad |= (cols[c, :used] < bounds[j, c, 0]) | (cols[c, :used] > bounds[j, c, 1])
            want[j, bad] = K.LOWEST
        v = np.ascontiguousarray(codes.view(np.int32).T)
        qw = np.ascontiguousarray(q.view(np.int32))
        qpad = np.concatenate((qw, np.repeat(qw[:1], w - m, 0)))
        gpu = self.gpu
        bufs = [gpu.alloc(a.nbytes).upload(a.view(np.uint32)) for a in (v, qpad, cols, bounds)]
        d_v, d_q, d_c, d_b = bufs
        d_o = gpu.alloc(4 * w * pitch).upload(np.full(w * pitch, 12345, np.uint32))
        sizes = [v.size, qpad.size, (w - 1) * pitch + used, cols.size, bounds.size]
        if shrink is not None:
            sizes[shrink] -= 1
        self.status.upload(np.zeros(1, np.uint32))
        gpu.launch(self.fn[w], -(-used // 16) * 32, [d_v, d_q, d_o, d_c, d_b, self.status, *map(C.c_uint64, sizes),
                                                      *map(C.c_uint32, (words, pitch, ncols, used))])
        gpu.sync()
        fault = int(self.status.download(1, np.int32)[0])
        got = d_o.download(w * pitch, np.int32).reshape(w, pitch)
        for b in (*bufs, d_o):
            b.free()
        return fault, got, want

    def test_same_scores_as_numpy(self):
        seed = 0
        for w, m in [(1, 1), (2, 1), (2, 2), (4, 3), (8, 8), (8, 5), (16, 16), (16, 9), (32, 32), (32, 17)]:
            for words, pitch, used in [(192, 4100, 4093), (13, 70, 33), (8, 16, 1), (5, 32, 17), (192, 1024, 1024)]:
                for ncols, filt in [(1, False), (3, True)]:
                    seed += 1
                    with self.subTest(w=w, m=m, words=words, used=used, filt=filt):
                        fault, got, want = self.launch(w, m, words, pitch, used, ncols, filt, seed)
                        self.assertEqual(fault, 0)
                        for j in range(m):
                            np.testing.assert_array_equal(got[j, :used], want[j])
                        self.assertTrue((got[:, used:] == 12345).all())      # không ghi ra ngoài các hàng dùng

    def test_declared_size_too_small_is_a_fault(self):
        for region in range(5):
            with self.subTest(region=region):
                fault, got, _ = self.launch(16, 16, 13, 70, 33, 2, True, 99, shrink=region)
                self.assertEqual(fault, 1)
                self.assertTrue((got == 12345).all())                         # lỗi thì không ghi gì


if __name__ == "__main__":
    unittest.main()
