"""Chia nhóm theo cột (partition_by), biên min–max của đoạn, đổi chỗ đoạn nóng/nguội trên card.

Điều bắt buộc: bỏ qua đoạn hay đổi chỗ chỉ ảnh hưởng tốc độ, kết quả vẫn giống hệt bản tham chiếu và giống hệt
bộ sưu tập không chia nhóm, ở mọi cách đặt đoạn (card, chép tạm, CPU), qua ghi đè/xoá/dọn/ảnh chụp/mở lại.
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from test_core import COLS, DIM, GPU, MODES, SCALE, Base, Reference, answers, clustered, ref_answers, run, workload

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from synvec import BadRequest, collection as collection_module  # noqa: E402
from synvec.client import Client  # noqa: E402
from test_server import KEYS, Server, tenants  # noqa: E402


def single_group(col):
    """Mỗi đoạn chia nhóm chỉ chứa một giá trị của cột chia nhóm (trừ đoạn chung)."""
    for seg in col.segments:
        if seg.part is not None and seg.used:
            assert seg.zone[col.part_col, 0] == seg.zone[col.part_col, 1] == seg.part, (seg.part, seg.zone)


class TestPartition(Base):
    def test_matches_reference_and_unpartitioned_in_every_mode(self):
        ops, queries, filters = workload()
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                db = self.open(name, gpu, budget)
                plain = db.create("t", "plain", DIM, COLS, scale=SCALE)
                part = db.create("t", "part", DIM, COLS, scale=SCALE, partition_by="g")
                ref = Reference(COLS, SCALE)
                run(plain, ref, ops)
                run(part, Reference(COLS, SCALE), ops)
                single_group(part)
                want = answers(plain, queries, filters)
                self.assertEqual(answers(part, queries, filters), want)
                self.assertSame(answers(part, queries, filters), ref_answers(ref, queries, filters))

    def test_filter_on_group_column_skips_other_segments(self):
        ops, queries, _ = workload()
        db = self.open("cpu")
        col = db.create("t", "part", DIM, COLS, scale=SCALE, partition_by="g")
        run(col, Reference(COLS, SCALE), ops)
        before = col.info()["skipped_scans"]
        col.search(queries[0], 10, {"g": 3})
        skipped = col.info()["skipped_scans"] - before
        parts_of_3 = sum(1 for s in col.segments if s.used and s.part == 3)
        self.assertEqual(skipped, sum(1 for s in col.segments if s.used) - parts_of_3)
        self.assertGreater(skipped, 0)
        before = col.info()["skipped_scans"]
        col.search(queries[0], 10)                                   # không lọc: không bỏ đoạn nào
        self.assertEqual(col.info()["skipped_scans"], before)

    def test_zone_skips_without_partition_too(self):
        """Không chia nhóm vẫn bỏ được đoạn khi dữ liệu tình cờ xếp theo cột (ghi lần lượt từng nhóm)."""
        db = self.open("cpu")
        col = db.create("t", "c", DIM, COLS, scale=SCALE)
        rng = np.random.default_rng(5)
        for g in range(3):
            col.upsert(range(g * 1000, g * 1000 + 1000), clustered(rng, 1000), [{"g": g, "y": 1}] * 1000)
        before = col.info()["skipped_scans"]
        got = col.search(clustered(rng, 1)[0], 5, {"g": 2})
        self.assertGreater(col.info()["skipped_scans"], before)
        self.assertTrue(all(2000 <= h["id"] < 3000 for h in got))

    def test_overflow_groups_share_segments(self):
        """Quá MAX_PARTS giá trị: phần dư vào đoạn chung, kết quả vẫn đúng."""
        ops, queries, filters = workload()
        with mock.patch.object(collection_module, "MAX_PARTS", 3):
            for name, gpu, budget in MODES:
                with self.subTest(mode=name):
                    db = self.open(f"o{name}", gpu, budget)
                    col = db.create("t", "part", DIM, COLS, scale=SCALE, partition_by="g")
                    ref = Reference(COLS, SCALE)
                    run(col, ref, ops)
                    self.assertTrue(any(s.part is None and s.used for s in col.segments))
                    self.assertLessEqual(len({s.part for s in col.segments if s.part is not None}), 3)
                    self.assertSame(answers(col, queries, filters), ref_answers(ref, queries, filters))

    def test_compact_snapshot_and_reopen_keep_groups(self):
        ops, queries, filters = workload()
        db = self.open("cpu")
        col = db.create("t", "part", DIM, COLS, scale=SCALE, partition_by="g")
        ref = Reference(COLS, SCALE)
        run(col, ref, ops)
        rng = np.random.default_rng(9)
        dead = list(range(0, 3500, 3))
        col.delete(dead)
        ref.delete(dead)
        col.compact()
        single_group(col)
        self.assertEqual(col.dead, 0)
        self.assertSame(answers(col, queries, filters), ref_answers(ref, queries, filters))
        db = self.reopen(db, "cpu")
        col = db.get("t", "part")
        self.assertEqual(col.recovery["method"], "snapshot")
        single_group(col)
        self.assertSame(answers(col, queries, filters), ref_answers(ref, queries, filters))
        # sau khi mở lại, ghi tiếp vào đúng đoạn của nhóm (không mở thêm đoạn nhỏ cho mỗi giá trị cũ)
        count = len(col.segments)
        more = list(range(5000, 5010))
        v = clustered(rng, 10)
        cols = [{"g": 3, "y": 2001}] * 10
        col.upsert(more, v, cols)
        ref.upsert(more, v, cols)
        self.assertLessEqual(len(col.segments), count + 1)
        self.assertSame(answers(col, queries, filters), ref_answers(ref, queries, filters))

    def test_rebuild_from_sqlite_matches_snapshot_state(self):
        ops, queries, filters = workload()
        db = self.open("cpu")
        col = db.create("t", "part", DIM, COLS, scale=SCALE, partition_by="g")
        ref = Reference(COLS, SCALE)
        run(col, ref, ops)
        want = answers(col, queries, filters)
        db.close()
        self.dbs.remove(db)
        (self.tmp / "cpu" / "t" / "part" / "snapshot.bin").unlink(missing_ok=True)
        db = self.open("cpu")
        col = db.get("t", "part")
        self.assertEqual(col.recovery["method"], "rebuild")
        single_group(col)
        self.assertEqual(answers(col, queries, filters), want)

    def test_old_collection_without_partition_opens_unchanged(self):
        db = self.open("cpu")
        col = db.create("t", "c", DIM, COLS, scale=SCALE)
        self.assertIsNone(col.info()["partition_by"])
        self.assertIsNone(col.part_col)

    def test_bad_partition_column_is_refused(self):
        db = self.open("cpu")
        for bad in ("zz", "", 5, ["g"]):
            with self.assertRaises(BadRequest, msg=repr(bad)):
                db.create("t", "c", DIM, COLS, scale=SCALE, partition_by=bad)
        with self.assertRaises(BadRequest):
            db.create("t", "d", DIM, [], scale=SCALE, partition_by="g")

    def test_empty_collection_and_empty_filter(self):
        db = self.open("cpu")
        col = db.create("t", "c", DIM, COLS, scale=SCALE, partition_by="g")
        self.assertEqual(col.search(np.ones(DIM), 5, {"g": 1}), [])
        col.upsert([1], np.ones((1, DIM)), [{"g": 1, "y": 1}])
        self.assertEqual(col.search(np.ones(DIM), 5, {"g": 2}), [])
        self.assertEqual([h["id"] for h in col.search(np.ones(DIM), 5, {"g": 1})], [1])
        col.delete([1])
        self.assertEqual(col.search(np.ones(DIM), 5, {"g": 1}), [])

    def test_many_values_in_one_batch(self):
        rng = np.random.default_rng(2)
        n = 600
        db = self.open("cpu")
        col = db.create("t", "c", DIM, COLS, scale=SCALE, partition_by="g")
        v = clustered(rng, n)
        cols = [{"g": int(i % 40) - 20, "y": i} for i in range(n)]       # kể cả giá trị âm
        col.upsert(range(n), v, cols)
        ref = Reference(COLS, SCALE)
        ref.upsert(list(range(n)), v, cols)
        q = clustered(rng, 3)
        for flt in (None, {"g": -20}, {"g": [-3, 4]}, {"g": 19}, {"g": 99}):
            for x in q:
                self.assertEqual([(h["id"], h["score"]) for h in col.search(x, 10, flt)], ref.search(x, 10, flt))
        single_group(col)

    def test_concurrent_writes_compaction_and_searches(self):
        """Ghi, dọn và tìm đồng thời trên bộ sưu tập chia nhóm: không lỗi, cuối cùng đúng bản tham chiếu."""
        import threading
        rng = np.random.default_rng(4)
        db = self.open("cpu" if GPU is None else "gpu", GPU, None)
        col = db.create("t", "c", DIM, COLS, scale=SCALE, partition_by="g")
        ref = Reference(COLS, SCALE)
        base = clustered(rng, 600)
        cols = [{"g": i % 6, "y": i} for i in range(600)]
        col.upsert(range(600), base, cols)
        ref.upsert(list(range(600)), base, cols)
        stop, errors, q = threading.Event(), [], clustered(rng, 2)

        def reader():
            try:
                while not stop.is_set():
                    for flt in (None, {"g": 2}, {"g": [1, 4]}):
                        col.search(q[0], 5, flt)
            except BaseException as e:      # noqa: BLE001
                errors.append(e)

        def compactor():
            try:
                while not stop.is_set():
                    col.compact()
            except BaseException as e:      # noqa: BLE001
                errors.append(e)

        threads = [threading.Thread(target=reader) for _ in range(3)] + [threading.Thread(target=compactor)]
        for t in threads:
            t.start()
        try:
            for step in range(12):
                ids = list(range(step * 40, step * 40 + 80))        # ghi đè một phần, thêm mới, đổi nhóm
                v = clustered(rng, len(ids))
                c = [{"g": (i + step) % 7, "y": i} for i in ids]
                col.upsert(ids, v, c)
                ref.upsert(ids, v, c)
                gone = ids[:10]
                col.delete(gone)
                ref.delete(gone)
        finally:
            stop.set()
            for t in threads:
                t.join()
        self.assertEqual(errors, [])
        _, queries, filters = workload()
        self.assertSame(answers(col, queries, filters, ks=(10,)), ref_answers(ref, queries, filters, ks=(10,)))

    @unittest.skipIf(GPU is None, "cần card")
    def test_hot_segment_moves_onto_the_card(self):
        ops, queries, _ = workload()
        db = self.open("gpu", GPU, None, result_cache=0)    # độ nóng tính từ lượt quét thật, câu lặp trúng đệm thì không quét
        col = db.create("t", "part", DIM, COLS, scale=SCALE, partition_by="g")
        ref = Reference(COLS, SCALE)
        run(col, ref, ops)
        hot = next(s for s in col.segments if s.used and s.part == 4)
        want = [(h["id"], h["score"]) for h in col.search(queries[0], 10, {"g": 4})]
        db.unplace(hot)                                              # đoạn nóng bị đẩy ra ngoài
        need = hot.codes.nbytes + hot.cols.nbytes + 4 * 64 * hot.cap
        db.budget = db.gpu_used + need // 2                          # hết chỗ: muốn lên phải có đoạn nguội nhường
        self.assertIsNone(hot.d_codes)
        for _ in range(3 * collection_module.REBALANCE_EVERY):
            got = [(h["id"], h["score"]) for h in col.search(queries[0], 10, {"g": 4})]
            self.assertEqual(got, want)
        self.assertIsNotNone(hot.d_codes)
        self.assertGreaterEqual(col.info()["swaps"], 1)
        self.assertLessEqual(db.gpu_used, db.budget + need)          # không vượt hạn mức quá một đoạn
        _, queries2, filters = workload()
        self.assertSame(answers(col, queries2, filters), ref_answers(ref, queries2, filters))

    @unittest.skipIf(GPU is None, "cần card")
    def test_no_swap_when_everything_is_equally_cold(self):
        ops, queries, filters = workload()
        db = self.open("gpu", GPU, 1)                                # không đoạn nào vào card
        col = db.create("t", "part", DIM, COLS, scale=SCALE, partition_by="g")
        run(col, Reference(COLS, SCALE), ops)
        for _ in range(4 * collection_module.REBALANCE_EVERY):
            col.search(queries[0], 5)
        self.assertEqual(col.info()["swaps"], 0)
        self.assertEqual(col.info()["resident_segments"], 0)


class TestPartitionOverNetwork(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="synvec_part_"))
        cls.leader = Server(dict(root=str(cls.tmp / "leader"), host="127.0.0.1", port=0, gpu=GPU, segment_rows=500,
                                 snapshot_every_s=0, tenants=tenants(KEYS)))
        cls.follower = Server(dict(root=str(cls.tmp / "follower"), host="127.0.0.1", port=0, gpu=None,
                                   snapshot_every_s=0, tenants=tenants(KEYS), follow=[dict(
                                       leader=cls.leader.url, key="a_repl", tenant="a", collections=["kb"],
                                       interval_s=0.05)]))
        cls.admin = Client(cls.leader.url, "a_admin")
        cls.c = Client(cls.leader.url, "a_write")

    @classmethod
    def tearDownClass(cls):
        cls.c.close()
        cls.admin.close()
        cls.follower.stop()
        cls.leader.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_follower_inherits_partitioning_and_answers_the_same(self):
        import time
        info = self.admin.create("kb", dim=8, columns=["dom"], partition_by="dom")
        self.assertEqual(info["partition_by"], "dom")
        rng = np.random.default_rng(1)
        v = rng.standard_normal((300, 8)).astype(np.float32)
        self.c.upsert("kb", list(range(300)), v, {"dom": [i % 5 for i in range(300)]})
        deadline = time.time() + 20
        follower = None
        while time.time() < deadline:
            try:
                follower = self.follower.db.get("a", "kb")
                if follower.info()["seq"] >= 300:        # seq của chỉ mục; store.seq tăng trước khi chỉ mục có hàng
                    break
            except KeyError:
                pass
            time.sleep(0.05)
        self.assertIsNotNone(follower)
        self.assertEqual(follower.meta.get("partition_by"), "dom")
        leader = self.leader.db.get("a", "kb")
        for flt in (None, {"dom": 2}, {"dom": [1, 3]}):
            want = [(h["id"], h["score"]) for h in leader.search(v[7], 10, flt)]
            self.assertEqual([(h["id"], h["score"]) for h in follower.search(v[7], 10, flt)], want)
        self.assertGreater(leader.info()["skipped_scans"], 0)

    def test_bad_partition_over_http(self):
        from synvec.client import SynVecError
        with self.assertRaises(SynVecError) as cm:
            self.admin.create("bad", dim=8, columns=["dom"], partition_by="nope")
        self.assertEqual(cm.exception.status, 400)


if __name__ == "__main__":
    unittest.main()
