"""Kiểm tra lõi CSDL SynVec: đúng như bản tham chiếu, giống hệt trên card / chép tạm / CPU,
dọn hàng chết khi đang ghi, ảnh chụp hỏng, sập giữa chừng, sao lưu - khôi phục.

Chạy: python -m unittest discover -s tests -v   (trong H:/SynVec). Đặt SYNVEC_TEST_GPU=none để bỏ phần card.
"""
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from reference import Reference  # noqa: E402
from synvec import BadRequest, Database  # noqa: E402

GPU = None if os.environ.get("SYNVEC_TEST_GPU", "0") == "none" else int(os.environ.get("SYNVEC_TEST_GPU", "0"))
MODES = [("cpu", None, None)] + ([] if GPU is None else [("gpu", GPU, None), ("streamed", GPU, 1)])
DIM, COLS, SCALE = 48, ["g", "y"], 3.0


def clustered(rng, n, dim=DIM, centers=20):
    c = rng.standard_normal((centers, dim)).astype(np.float32)
    return (c[rng.integers(0, centers, n)] + 0.35 * rng.standard_normal((n, dim))).astype(np.float32)


def workload(seed=1):
    """Chuỗi thao tác cố định: ghi, ghi đè, xoá, có cột lọc."""
    rng = np.random.default_rng(seed)
    ops = []
    v = clustered(rng, 3000)
    ops.append(("upsert", list(range(3000)), v, [{"g": i % 7, "y": 2000 + i % 25} for i in range(3000)]))
    over = rng.choice(3000, 400, replace=False).tolist()
    ops.append(("upsert", over, clustered(rng, 400), [{"g": 9, "y": 2030} for _ in over]))
    ops.append(("delete", rng.choice(3000, 300, replace=False).tolist()))
    ops.append(("upsert", list(range(3000, 3500)), clustered(rng, 500), None))
    queries = clustered(rng, 12)
    filters = [None, {"g": 3}, {"y": [2010, 2014]}, {"g": 9}, {"g": [0, 2], "y": [2000, 2005]}, {"g": 42},
               {"y": [2024, 2010]}]
    return ops, queries, filters


def run(col, ref, ops):
    for op in ops:
        if op[0] == "upsert":
            col.upsert(op[1], op[2], op[3])
            ref.upsert(op[1], op[2], op[3])
        else:
            col.delete(op[1])
            ref.delete(op[1])


def answers(col, queries, filters, ks=(1, 10, 60), refines=(True, False)):
    out = []
    for q in queries:
        for f in filters:
            for k in ks:
                for r in refines:
                    out.append([(h["id"], h["score"]) for h in col.search(q, k, f, r)])
    return out


def ref_answers(ref, queries, filters, ks=(1, 10, 60), refines=(True, False)):
    return [ref.search(q, k, f, r) for q in queries for f in filters for k in ks for r in refines]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="synvec_test_"))
        self.dbs = []

    def tearDown(self):
        for db in self.dbs:
            db.close()
        shutil.rmtree(self.tmp)

    def open(self, sub, gpu=None, budget=None, segment_rows=700, **options):
        db = Database(self.tmp / sub, gpu=gpu, gpu_budget_bytes=budget, segment_rows=segment_rows,
                      snapshot_every_s=0, **options)
        self.dbs.append(db)
        return db

    def reopen(self, db, sub, **kw):
        db.close()
        self.dbs.remove(db)
        return self.open(sub, **kw)

    def assertSame(self, got, want):
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            self.assertEqual([i for i, _ in g], [i for i, _ in w])
            np.testing.assert_allclose([s for _, s in g], [s for _, s in w], rtol=1e-12, atol=1e-9)


class TestSemantics(Base):
    def test_matches_reference_in_every_mode(self):
        # thang 60: mã 8 bit rất thô (chỉ khoảng -5..5) -> nhiều hoà điểm, thứ tự 8 bit lệch nhiều, phải nới c
        for scale in (SCALE, 60.0):
            self.check_modes(scale)

    def check_modes(self, scale):
        ops, queries, filters = workload()
        results = {}
        for name, gpu, budget in MODES:
            with self.subTest(mode=name, scale=scale):
                db = self.open(f"{name}_{scale}", gpu, budget)
                col = db.create("t", "c", DIM, COLS, scale=scale)
                ref = Reference(COLS, scale)
                run(col, ref, ops)
                info = col.info()
                self.assertEqual(info["rows"], len(ref.rows))
                self.assertEqual(info["segments"], 6)
                if name == "gpu":
                    self.assertEqual(info["resident_segments"], 6)
                if name == "streamed":
                    self.assertEqual(info["resident_segments"], 0)
                results[name] = answers(col, queries, filters)
                self.assertSame(results[name], ref_answers(ref, queries, filters))
        for name in results:                     # giống hệt từng bit giữa các cách đặt đoạn
            self.assertEqual(results[name], results["cpu"], name)

    def test_inputs_rejected(self):
        db = self.open("bad")
        col = db.create("t", "c", 4, ["g"], scale=1.0)
        for call in (lambda: col.upsert([1], np.ones((1, 5))), lambda: col.upsert([1], [[np.nan] * 4]),
                     lambda: col.upsert([1], np.ones((1, 4)), [{"zz": 1}]),
                     lambda: col.upsert([1], np.ones((1, 4)), [{"g": True}]),
                     lambda: col.upsert([1], np.ones((1, 4)), [{"g": -2 ** 31}]),
                     lambda: col.search(np.ones(4), 5, {"nope": 1}),
                     lambda: db.create("t", "c", 4), lambda: db.create("t", "../x", 4),
                     lambda: db.create("t", "d", 0)):
            with self.assertRaises(BadRequest):
                call()
        self.assertEqual(col.search(np.ones(4), 5), [])
        col.upsert([1, 1, 2], [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], [{"g": 1}, {"g": 2}, {"g": 3}])
        hits = col.search([0, 1, 0, 0], 1)
        self.assertEqual((hits[0]["id"], hits[0]["columns"]), (1, {"g": 2}))     # bản cuối trong lô thắng
        self.assertEqual(col.info()["rows"], 2)
        self.assertEqual(col.search([0, 1, 0, 0], 5, {"g": [3, 1]}), [])         # khoảng rỗng

    def test_normalize_and_auto_scale(self):
        db = self.open("norm")
        col = db.create("t", "c", 8, normalize=True)
        rng = np.random.default_rng(3)
        v = rng.standard_normal((200, 8)).astype(np.float32) * 5
        col.upsert(range(200), v)
        self.assertIsNotNone(col.scale)
        hits = col.search(v[17], 1)
        self.assertEqual(hits[0]["id"], 17)
        self.assertAlmostEqual(hits[0]["score"], 1.0, places=5)


class TestDurability(Base):
    def test_compaction_while_writing(self):
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                db = self.open(f"cmp_{name}", gpu, budget, segment_rows=500)
                col = db.create("t", "c", DIM, COLS, scale=SCALE)
                ops, queries, filters = workload(2)
                ref = Reference(COLS, SCALE)
                run(col, ref, ops)
                col.delete(range(0, 3000, 2))
                stop = threading.Event()
                errors = []

                def writer():
                    rng = np.random.default_rng(9)
                    i = 0
                    try:
                        while not stop.is_set() or i < 20:
                            ids = rng.choice(4000, 30, replace=False).tolist()
                            col.upsert(ids, clustered(rng, 30), [{"g": 5, "y": 2001}] * 30)
                            col.delete(rng.choice(4000, 5, replace=False).tolist())
                            i += 1
                    except Exception as e:      # báo lỗi về luồng chính
                        errors.append(e)

                t = threading.Thread(target=writer)
                t.start()
                rep = col.compact()
                stop.set()
                t.join()
                self.assertEqual(errors, [])
                self.assertGreater(rep["dead_before"], rep["dead_after"])
                ref = Reference.from_sqlite(col.store.path, COLS, SCALE)
                self.assertEqual(col.info()["rows"], len(ref.rows))
                self.assertSame(answers(col, queries, filters), ref_answers(ref, queries, filters))
                db = self.reopen(db, f"cmp_{name}", gpu=gpu, budget=budget, segment_rows=500)
                col = db.get("t", "c")
                self.assertEqual(col.recovery["method"], "snapshot")
                self.assertSame(answers(col, queries, filters), ref_answers(ref, queries, filters))

    def test_snapshot_replay_and_corruption(self):
        db = self.open("snap")
        col = db.create("t", "c", DIM, COLS, scale=SCALE)
        ops, queries, filters = workload(4)
        ref = Reference(COLS, SCALE)
        run(col, ref, ops[:2])
        col.snapshot()
        run(col, ref, ops[2:])
        want = ref_answers(ref, queries, filters)
        db.cols[("t", "c")].snap_seq = 10 ** 9            # tắt ảnh chụp lúc đóng: buộc phát lại
        db = self.reopen(db, "snap")
        col = db.get("t", "c")
        self.assertEqual(col.recovery["method"], "snapshot")
        self.assertEqual(col.recovery["replayed"], 300 + 500)
        self.assertSame(answers(col, queries, filters), want)
        snap = self.tmp / "snap" / "t" / "c" / "snapshot.bin"
        data = bytearray(snap.read_bytes())
        db.close()
        self.dbs.remove(db)
        data[len(data) // 2] ^= 0x40
        snap.write_bytes(bytes(data))
        db = self.open("snap")
        col = db.get("t", "c")
        self.assertEqual(col.recovery["method"], "rebuild")
        self.assertIn("CRC32", col.recovery["reason"])
        self.assertSame(answers(col, queries, filters), want)
        db = self.reopen(db, "snap")                      # tệp vector mất -> dựng lại
        col = db.get("t", "c")
        self.assertEqual(col.recovery["method"], "snapshot")
        vec0 = sorted((self.tmp / "snap" / "t" / "c").glob("vec_g*_s0.f32"))[0]
        db.close()
        self.dbs.remove(db)
        vec0.unlink()
        db = self.open("snap")
        col = db.get("t", "c")
        self.assertEqual(col.recovery["method"], "rebuild")
        self.assertSame(answers(col, queries, filters), want)

    def test_kill_during_writes(self):
        for name, gpu in [("cpu", None)] + ([] if GPU is None else [("gpu", GPU)]):
            with self.subTest(mode=name):
                root = self.tmp / f"crash_{name}"
                p = subprocess.Popen([sys.executable, str(HERE / "crash_child.py"), str(root),
                                      "cpu" if gpu is None else str(gpu)], stdout=subprocess.PIPE, text=True)
                # trên Windows, python của môi trường cài riêng chỉ là vỏ: phải giết đúng tiến trình đang giữ dữ liệu
                child = int(p.stdout.readline().removeprefix("PID "))
                acked = -1
                for line in p.stdout:
                    if line.startswith("ACK"):
                        acked = int(line.split()[1])
                        if acked >= 50 * 40 - 1:
                            break
                os.kill(child, getattr(signal, "SIGKILL", signal.SIGTERM))     # Windows: SIGTERM cũng là giết ngay
                p.wait()
                p.stdout.close()
                db = self.open(f"crash_{name}", gpu, segment_rows=1024)
                col = db.get("t", "crash")
                self.assertIn(col.recovery["method"], ("snapshot", "rebuild"))
                ref = Reference.from_sqlite(col.store.path, ["g"], col.scale)
                for b in range((acked + 1) // 50):          # mọi lần ghi/xoá đã ACK đều còn
                    ids = range(b * 50, b * 50 + 50)
                    gone = set(ids[:10]) if b % 3 == 2 else set()
                    for i in ids:
                        self.assertEqual(i in ref.rows, i not in gone, i)
                self.assertEqual(col.info()["rows"], len(ref.rows))
                rng = np.random.default_rng(11)
                qs = rng.standard_normal((8, 32)).astype(np.float32)
                fl = [None, {"g": 2}]
                self.assertSame(answers(col, qs, fl), ref_answers(ref, qs, fl))

    def test_backup_restore_drop(self):
        db = self.open("bk")
        col = db.create("t", "c", DIM, COLS, scale=SCALE)
        ops, queries, filters = workload(5)
        ref = Reference(COLS, SCALE)
        run(col, ref, ops)
        rep = db.backup("t", "c", self.tmp / "backup1")
        self.assertEqual(rep["seq"], col.store.seq)
        col.upsert([99999], clustered(np.random.default_rng(0), 1))      # sau sao lưu: không có trong bản lưu
        db.drop("t", "c")
        self.assertFalse((self.tmp / "bk" / "t" / "c").exists())
        col = db.restore("t", "c", self.tmp / "backup1")
        self.assertEqual(col.recovery["method"], "rebuild")
        self.assertEqual(col.info()["rows"], len(ref.rows))
        self.assertSame(answers(col, queries, filters), ref_answers(ref, queries, filters))
        with self.assertRaises(BadRequest):
            db.restore("t", "c", self.tmp / "backup1")


if __name__ == "__main__":
    unittest.main()
