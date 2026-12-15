"""Nhiều agent hỏi cùng lúc: các câu được gộp vào một lượt quét mà kết quả vẫn giống hệt bản tham chiếu.

Chạy: python -m unittest discover -s tests -v. Đặt SYNVEC_TEST_GPU=none để bỏ phần card.
"""
import threading
import time
import unittest

import numpy as np

from test_core import COLS, DIM, GPU, MODES, SCALE, Base, Reference, clustered, run, workload
from synvec import BadRequest, Database
from synvec.batching import Combiner

FILTERS = [{"g": 3}, {"y": [2010, 2014]}, {"g": [0, 2], "y": [2000, 2005]}, {"g": 9}, {"g": 42}, {"g": [0, 9]}]


def asks(queries, count):
    """Câu hỏi trộn đủ loại: bộ lọc, k (k lớn buộc nới số ứng viên) và có/không nới khác nhau trong cùng một lượt."""
    return [(queries[i % len(queries)], (1, 10, 60)[i % 3], FILTERS[i % len(FILTERS)], i % 4 != 0)
            for i in range(count)]


def ids_scores(hits):
    return [(h["id"], h["score"]) for h in hits]


class Together:
    """Chạy mỗi hàm trên một luồng; join() ném lại lỗi đầu tiên và trả kết quả theo thứ tự."""

    def __init__(self, calls):
        self.out, self.errors = [None] * len(calls), [None] * len(calls)
        self.threads = [threading.Thread(target=self._one, args=(i, f), daemon=True) for i, f in enumerate(calls)]
        for t in self.threads:
            t.start()

    def _one(self, i, f):
        try:
            self.out[i] = f()
        except Exception as e:  # noqa: BLE001  (test xem lỗi của từng luồng)
            self.errors[i] = e

    def join(self):
        for t in self.threads:
            t.join(60)
            assert not t.is_alive(), "một luồng hỏi bị treo"
        return self.out


def wait_queued(col, n):
    end = time.monotonic() + 30
    while len(col.combiner.waiting) < n:
        assert time.monotonic() < end, f"chỉ xếp hàng được {len(col.combiner.waiting)}/{n} câu"
        time.sleep(0.001)


def changed_after_scan(col, change):
    """Chạy `change` đúng một lần ngay sau khi quét xong, trước khi người hỏi chốt kết quả. Trả về hàm cho biết số
    câu đã chốt ngoài khoá."""
    finish, done = col._finish, []

    def late(ask, part, cols):
        if not col.lock._is_owned():          # trong khoá thì người ghi thật không chen vào được
            if not done:
                change()
            done.append(ask)
        finish(ask, part, cols)

    col._finish = late
    return lambda: len(done)


def scans_for(queued, limit):
    """Số lượt quét khi `queued` câu cùng xếp hàng: cỡ lượt theo hàng chờ (hàng ngắn lấy nửa trần, hàng dài lấy cả trần)."""
    c, n = Combiner(None, None, limit), 0
    while queued:
        queued -= c._size(queued)
        n += 1
    return n


class TestBatching(Base):
    def one_by_one(self, col, ref, todo):
        """Đáp án khi hỏi lần lượt, đã đối chiếu với bản tham chiếu; lúc hỏi cùng lúc phải giống từng bit."""
        alone = [ids_scores(col.search(*a)) for a in todo]
        self.assertSame(alone, [ref.search(*a) for a in todo])
        return alone

    def build(self, mode, gpu, budget, **kw):
        db = Database(self.tmp / f"{mode}{len(self.dbs)}", gpu=gpu, gpu_budget_bytes=budget, segment_rows=600,
                      snapshot_every_s=0, **{"result_cache": 0, **kw})   # đếm lượt quét: câu lặp không được trúng đệm
        self.dbs.append(db)
        col = db.create("t", "c", DIM, COLS, scale=SCALE)
        ref = Reference(COLS, SCALE)
        ops, queries, _ = workload()
        run(col, ref, ops)
        return col, ref, queries

    def test_waiting_queries_share_one_scan(self):
        for mode, gpu, budget in MODES:
            col, ref, queries = self.build(mode, gpu, budget, max_batch=16)
            for count in (2, 3, 5, 8, 9, 16):           # đủ các cỡ nhân 2, 4, 8, 16 (có chỗ đệm)
                with self.subTest(mode=mode, count=count):
                    todo = asks(queries, count)
                    want = self.one_by_one(col, ref, todo)
                    before = col.info()
                    with col.lock:                      # giữ chỉ mục để mọi câu kịp xếp hàng
                        t = Together([lambda a=a: col.search(*a) for a in todo])
                        wait_queued(col, count)
                    got = [ids_scores(h) for h in t.join()]
                    self.assertEqual(t.errors, [None] * count)
                    self.assertEqual(got, want)
                    after = col.info()
                    self.assertEqual(after["scans"] - before["scans"], scans_for(count, 16))
                    self.assertEqual(after["searches"] - before["searches"], count)

    def test_many_queries_in_one_call(self):
        for (mode, gpu, budget), size in ((m, s) for m in MODES for s in (8, 16)):
            with self.subTest(mode=mode, size=size):
                col, ref, queries = self.build(mode, gpu, budget, max_batch=size)
                self.assertEqual(col.db.max_batch, size)
                qs = np.concatenate([queries] * 4)[:2 * size + 4]     # ba lượt: hai lượt đầy và một lượt 4 câu
                want = self.one_by_one(col, ref, [(q, 60, {"g": [0, 9]}, True) for q in qs])
                before = col.info()["scans"]
                got = col.search_many(qs, 60, {"g": [0, 9]})
                self.assertEqual(col.info()["scans"] - before, 3)
                self.assertEqual([ids_scores(h) for h in got], want)
                self.assertEqual(col.search_many([], 5), [])
                self.assertEqual(col.search_many(qs[:2], 5, {"g": [5, 1]}), [[], []])

    def test_agents_while_others_write(self):
        """Người hỏi chỉ lọc trong nhóm g 0..9; người ghi chỉ thêm/xoá nhóm g=100, nên đáp án phải không đổi."""
        for mode, gpu, budget in MODES:
            with self.subTest(mode=mode):
                col, ref, queries = self.build(mode, gpu, budget)
                todo = asks(queries, 36)
                want = self.one_by_one(col, ref, todo)
                stop = threading.Event()

                def write():
                    rng, at = np.random.default_rng(5), 10_000
                    while not stop.is_set():
                        ids = list(range(at, at + 40))
                        col.upsert(ids, clustered(rng, 40), [{"g": 100, "y": 1000}] * 40)
                        col.delete(ids[::2])
                        at += 40
                    return at

                def agent(seed):
                    order = np.random.default_rng(seed).permutation(len(todo))
                    return [i for i in order if ids_scores(col.search(*todo[i])) != want[i]]

                writer = Together([write])
                agents = Together([lambda s=s: agent(s) for s in range(12)])
                try:
                    wrong = agents.join()
                finally:
                    stop.set()
                    written = writer.join()[0]
                self.assertEqual(agents.errors + writer.errors, [None] * 13)
                self.assertEqual(wrong, [[]] * 12)
                self.assertGreater(written, 10_000)

    def test_every_waiting_caller_gets_the_error(self):
        col, _, queries = self.build("cpu", None, None)
        with col.lock:
            t = Together([lambda q=q: col.search(q, 5) for q in queries[:5]])
            wait_queued(col, 5)
            col.close(snapshot=False)
        t.join()
        self.assertEqual([type(e) for e in t.errors], [BadRequest] * 5)

    def test_answer_is_from_the_moment_of_the_scan(self):
        """Ghi đè, xoá, thêm (nới đoạn), gộp đoạn, đóng bộ xảy ra giữa lúc quét và lúc chốt: kết quả vẫn là của lúc
        quét."""
        for mode, gpu, budget in MODES:
            def overwrite(col, ids):
                col.upsert(ids, clustered(np.random.default_rng(3), len(ids)), [{"g": 100, "y": 1}] * len(ids))

            def grow(col, ids):
                rng = np.random.default_rng(4)
                col.upsert(list(range(50_000, 51_500)), clustered(rng, 1500), [{"g": 100, "y": 2}] * 1500)

            def compact(col, ids):
                col.delete(ids)
                col.compact()

            def close(col, ids):
                col.close(snapshot=False)

            for change in (overwrite, grow, compact, close):
                with self.subTest(mode=mode, change=change.__name__):
                    col, ref, queries = self.build(mode, gpu, budget)
                    before = col.search(queries[0], 60)
                    self.assertSame([ids_scores(before)], [ref.search(queries[0], 60, None, True)])
                    ids = [h["id"] for h in before]
                    finished = changed_after_scan(col, lambda: change(col, ids))
                    got = col.search(queries[0], 60)
                    self.assertEqual(got, before)                   # cả id, điểm lẫn cột
                    self.assertEqual(finished(), int(mode == "gpu"))     # CPU hay vector ngoài card: chốt trong khoá

    def test_full_card_path_finishes_outside_the_lock(self):
        if GPU is None:
            self.skipTest("không có card")
        col, ref, queries = self.build("gpu", GPU, None)
        finish, held = col._finish, []

        def spy(ask, part, cols):
            held.append(col.lock._is_owned())
            finish(ask, part, cols)

        col._finish = spy
        qs = np.concatenate([queries] * 4)[:40]
        got = col.search_many(qs, 10)
        self.assertEqual(held, [False] * 40)
        self.assertSame([ids_scores(h) for h in got], [ref.search(q, 10, None, True) for q in qs])

    def test_error_while_finishing_reaches_only_that_caller(self):
        if GPU is None:
            self.skipTest("không có card")
        col, ref, queries = self.build("gpu", GPU, None)
        finish = col._finish

        def broken(ask, part, cols):
            if ask.k == 7:
                raise RuntimeError("hỏng lúc chốt")
            finish(ask, part, cols)

        col._finish = broken
        with col.lock:
            t = Together([lambda k=k: col.search(queries[0], k) for k in (5, 7, 9)])
            wait_queued(col, 3)
        t.join()
        self.assertEqual([type(e) for e in t.errors], [type(None), RuntimeError, type(None)])
        self.assertEqual([len(t.out[0]), len(t.out[2])], [5, 9])
        self.assertEqual(len(col.search(queries[0], 5)), 5)      # lượt sau vẫn chạy

    def test_batch_size_is_configurable(self):
        for bad in (0, 33, 2.0, True):
            with self.subTest(bad=bad), self.assertRaises(BadRequest):
                Database(self.tmp / "bad", gpu=None, snapshot_every_s=0, max_batch=bad)
        for size in (1, 3, 8, 11, 17, 32):
            with self.subTest(size=size):
                col, ref, queries = self.build("gpu", GPU, None, max_batch=size)
                count = 7 if size < 17 else 3 * size // 2     # đủ câu để lượt thật dùng cỡ 16 / 32 (tensor core)
                todo = asks(queries, count)
                want = self.one_by_one(col, ref, todo)
                before = col.info()["scans"]
                with col.lock:
                    t = Together([lambda a=a: col.search(*a) for a in todo])
                    wait_queued(col, count)
                self.assertEqual([ids_scores(h) for h in t.join()], want)
                self.assertEqual(col.info()["scans"] - before, scans_for(count, size))


if __name__ == "__main__":
    unittest.main()
