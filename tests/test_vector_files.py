"""Vector của lô lớn chỉ ghi một lần, vào tệp vectors_<G>.bin cạnh data.db. Phải giữ nguyên mọi lời hứa cũ: kết quả
giống hệt, đã trả lời là đã bền (kể cả bị giết giữa chừng), sao lưu, chép sang máy khác, và trả lại chỗ đĩa."""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import synvec.database as DB  # noqa: E402
import synvec.store as ST  # noqa: E402
from synvec import BadRequest, Database  # noqa: E402
from reference import Reference  # noqa: E402

DIM, BIG, SMALL = 16, 300, 40

# Chạy trong tiến trình con, chết ngay tại điểm đã chọn (như mất điện / bị giết).
DIE = """
import os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import synvec.store as ST
from synvec import Database
ST.FILE_ROWS, ST.FILE_BYTES, ST.RECLAIM_ROWS = 100, 0, 100
point, root = sys.argv[2], sys.argv[3]
db = Database(root, gpu=None, snapshot_every_s=0, segment_rows=256)
col = db.get("t", "c")
die = lambda *a: os._exit(9)
new = np.full((300, 16), 0.5, np.float32)
if point == "before_vectors":
    ST._Append._run = die
elif point == "half_vectors":
    def half(self, f, vecs, folder):
        f.write(bytes(len(vecs) * 32))
        os._exit(9)
    ST._Append._run = half
elif point == "before_commit":
    def commit(self, job):
        job.wait()
        os._exit(9)
    ST.Store._commit = commit
elif point == "after_commit":
    real = ST.Store._commit
    def commit(self, job):
        real(self, job)
        os._exit(9)
    ST.Store._commit = commit
elif point in ("reclaim_midway", "reclaim_before_unlink"):
    import pathlib
    if point == "reclaim_midway":
        real, seen = ST.Store._commit, []
        def commit(self, job):
            real(self, job)
            seen.append(1)
            if len(seen) == 2:
                os._exit(9)
        ST.Store._commit = commit
    else:
        pathlib.Path.unlink = die
    col.reclaim(force=True)
    sys.exit(1)
col.upsert(range(10000, 10300), new)
sys.exit(1)
"""


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="synvec_vecfile_"))
        self.root = self.tmp / "db"
        for name, value in (("FILE_ROWS", 100), ("FILE_BYTES", 0), ("RECLAIM_ROWS", 100)):
            patch = mock.patch.object(ST, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.db = self.open()
        self.rng = np.random.default_rng(11)
        self.col = self.db.create("t", "c", DIM, scale=3.0)
        self.folder = self.col.dir

    def tearDown(self):
        if self.db is not None:
            self.db.close()
        shutil.rmtree(self.tmp)

    def open(self):
        return Database(self.root, gpu=None, snapshot_every_s=0, segment_rows=256, result_cache=0)

    def shut(self):
        self.db.close()
        self.db = None

    def reopen(self, rebuild=False):
        if self.db is not None:
            self.shut()
        if rebuild:                                  # bỏ mọi thứ dựng lại được: chỉ còn nguồn sự thật
            (self.folder / "snapshot.bin").unlink(missing_ok=True)
            for p in self.folder.glob("vec_g*_s*.f32"):
                p.unlink()
        self.db = self.open()
        self.col = self.db.get("t", "c")
        return self.col

    def vectors(self, n):
        return self.rng.standard_normal((n, DIM)).astype(np.float32)

    def stored(self):
        """(số hàng để vector trong SQLite, số hàng trỏ ra tệp)."""
        con = sqlite3.connect(f"file:{self.folder / 'data.db'}?mode=ro", uri=True)
        try:
            kinds = dict(con.execute("SELECT typeof(vec), COUNT(*) FROM rows WHERE deleted = 0 GROUP BY 1"))
        finally:
            con.close()
        return kinds.get("blob", 0), kinds.get("integer", 0)

    def files(self):
        return [p.name for _, p in ST.vector_files(self.folder)]

    def assert_matches(self, col, ref):
        self.assertEqual(col.info()["rows"], len(ref.rows))
        for q in np.random.default_rng(5).standard_normal((8, DIM)).astype(np.float32):
            self.assertEqual([(h["id"], h["score"]) for h in col.search(q, 40)], ref.search(q, 40))


class TestLayout(Base):
    def test_only_large_batches_leave_sqlite(self):
        self.col.upsert(range(SMALL), self.vectors(SMALL))
        self.assertEqual((self.stored(), self.files()), ((SMALL, 0), []))
        self.col.upsert(range(1000, 1000 + BIG), self.vectors(BIG))
        self.assertEqual(self.stored(), (SMALL, BIG))
        self.assertEqual((self.folder / "vectors_1.bin").stat().st_size, BIG * DIM * 4)

    def test_answers_are_the_same_live_after_reopen_and_after_a_full_rebuild(self):
        ref = Reference([], 3.0)
        for ids, n in ((range(SMALL), SMALL), (range(20, 20 + BIG), BIG), (range(5, 35), 30),
                       (range(200, 200 + BIG), BIG)):
            v = self.vectors(n)
            self.col.upsert(ids, v)
            ref.upsert(ids, v)
        gone = list(range(10, 400, 3))
        self.col.delete(gone)
        ref.delete(gone)
        self.assertTrue(all(self.stored()))
        self.assert_matches(self.col, ref)
        self.assert_matches(self.col, Reference.from_sqlite(self.folder / "data.db", [], 3.0))
        self.assert_matches(self.reopen(), ref)
        self.assert_matches(self.reopen(rebuild=True), ref)
        self.assertEqual(self.col.recovery["method"], "rebuild")

    def test_changes_hand_out_the_vector_bytes(self):
        v = self.vectors(BIG)
        self.col.upsert(range(BIG), v)
        rows = self.col.changes(0, BIG + 10)
        self.assertEqual([r[3] for r in rows], [x.tobytes() for x in v])
        self.assertEqual([r[3] for r in self.col.changes(123, 50)], [x.tobytes() for x in v[123:173]])

    def test_older_synvec_is_locked_out_only_once_vectors_leave_sqlite(self):
        """Bản trước tính năng này mở bằng int(meta dim); mở được thì nó sẽ sao lưu thiếu hết vector."""
        def raw():
            con = sqlite3.connect(f"file:{self.folder / 'data.db'}?mode=ro", uri=True)
            try:
                return json.loads(con.execute("SELECT value FROM meta WHERE key = 'dim'").fetchone()[0])
            finally:
                con.close()

        self.col.upsert(range(SMALL), self.vectors(SMALL))
        self.assertEqual(int(raw()), DIM)
        self.col.upsert(range(BIG), self.vectors(BIG))
        with self.assertRaises(ValueError):
            int(raw())
        self.assertEqual((self.reopen().dim, self.col.info()["dim"]), (DIM, DIM))

    def test_a_database_from_before_this_feature_opens_as_is(self):
        v = self.vectors(BIG)
        with mock.patch.object(ST, "FILE_ROWS", 10 ** 9):
            self.col.upsert(range(BIG), v)
        ref = Reference([], 3.0)
        ref.upsert(range(BIG), v)
        self.assert_matches(self.reopen(rebuild=True), ref)


class TestFailures(Base):
    def test_disk_full_while_writing_vectors_commits_nothing(self):
        first = self.vectors(BIG)
        self.col.upsert(range(BIG), first)
        with mock.patch.object(os, "fsync", side_effect=OSError(28, "No space left on device")):
            with self.assertRaises(OSError):
                self.col.upsert(range(1000, 1000 + BIG), self.vectors(BIG))
        self.assertEqual((self.col.store.seq, self.col.store.count()), (BIG, BIG))
        later = self.vectors(BIG)
        self.col.upsert(range(2000, 2000 + BIG), later)
        ref = Reference([], 3.0)
        ref.upsert(range(BIG), first)
        ref.upsert(range(2000, 2000 + BIG), later)
        self.assert_matches(self.reopen(rebuild=True), ref)

    def test_sqlite_failing_waits_for_the_vector_writer(self):
        self.col.upsert(range(BIG), self.vectors(BIG))
        started, release = threading.Event(), threading.Event()
        real = ST._Append._run

        def slow(*args):
            started.set()
            release.wait(10)
            real(*args)

        threading.Timer(0.3, release.set).start()
        with mock.patch.object(ST._Append, "_run", slow):
            with self.assertRaises(Exception):
                self.col.store.write([(i, np.ones(DIM, np.float32), object(), None) for i in range(BIG)], [])
        self.assertTrue(release.is_set())          # chỉ trở về sau khi luồng ghi tệp đã xong
        self.assertFalse(self.col.store.db.in_transaction)

    def test_a_missing_vector_file_is_an_error_not_a_wrong_answer(self):
        self.col.upsert(range(BIG), self.vectors(BIG))
        self.shut()
        os.truncate(self.folder / "vectors_1.bin", 100)
        (self.folder / "snapshot.bin").unlink(missing_ok=True)
        self.db = self.open()
        with self.assertRaisesRegex(RuntimeError, "bị cụt"):
            self.db.get("t", "c")


class TestKilled(Base):
    def setUp(self):
        super().setUp()
        a, b = self.vectors(BIG), self.vectors(BIG)
        self.col.upsert(range(BIG), a)
        self.col.upsert(range(100, 100 + BIG), b)
        self.ref = Reference([], 3.0)
        self.ref.upsert(range(BIG), a)
        self.ref.upsert(range(100, 100 + BIG), b)
        self.shut()

    def die(self, point):
        r = subprocess.run([sys.executable, "-c", DIE, str(HERE.parent), point, str(self.root)],
                           capture_output=True, text=True, errors="replace", timeout=120)
        self.assertEqual(r.returncode, 9, r.stderr)

    def survives(self, point, committed):
        self.die(point)
        if committed:
            self.ref.upsert(range(10000, 10300), np.full((300, DIM), 0.5, np.float32))
        self.assert_matches(self.reopen(rebuild=True), self.ref)
        v = self.vectors(BIG)                       # và vẫn ghi tiếp được, sau phần dở dang
        self.col.upsert(range(20000, 20000 + BIG), v)
        self.ref.upsert(range(20000, 20000 + BIG), v)
        self.assert_matches(self.reopen(rebuild=True), self.ref)

    def test_before_any_vector_is_written(self):
        self.survives("before_vectors", False)

    def test_halfway_through_the_vectors(self):
        self.survives("half_vectors", False)

    def test_vectors_durable_but_not_committed(self):
        self.survives("before_commit", False)

    def test_right_after_commit_before_the_index_knows(self):
        self.survives("after_commit", True)

    def test_halfway_through_reclaiming(self):
        self.survives("reclaim_midway", False)

    def test_reclaimed_but_old_file_not_yet_deleted(self):
        self.survives("reclaim_before_unlink", False)


class TestReclaim(Base):
    def test_overwritten_and_deleted_vectors_give_their_space_back(self):
        ref = Reference([], 3.0)
        for _ in range(6):
            v = self.vectors(BIG)
            self.col.upsert(range(BIG), v)
            ref.upsert(range(BIG), v)
        small = self.vectors(SMALL)
        self.col.upsert(range(5000, 5000 + SMALL), small)
        ref.upsert(range(5000, 5000 + SMALL), small)
        self.col.delete(range(50))
        ref.delete(range(50))
        self.assertFalse(self.col.reclaim())                 # thừa chưa tới mức đáng làm
        with mock.patch.object(ST, "FILE_SLACK", 0):
            self.assertTrue(self.col.reclaim())
            self.assertFalse(self.col.reclaim())             # gom xong thì không gom lại
        self.assertEqual(self.files(), ["vectors_2.bin"])
        self.assertEqual((self.folder / "vectors_2.bin").stat().st_size, (BIG - 50) * DIM * 4)
        self.assertEqual(self.stored(), (SMALL, BIG - 50))
        self.assert_matches(self.col, ref)
        self.assert_matches(self.reopen(rebuild=True), ref)

    def test_nothing_left_at_all(self):
        self.col.upsert(range(BIG), self.vectors(BIG))
        self.col.delete(range(BIG))
        self.assertTrue(self.col.reclaim(force=True))
        self.assertEqual(self.files(), [])
        v = self.vectors(BIG)
        self.col.upsert(range(BIG), v)
        ref = Reference([], 3.0)
        ref.upsert(range(BIG), v)
        self.assert_matches(self.reopen(rebuild=True), ref)

    def test_readers_and_writers_keep_going_while_reclaiming(self):
        for start in range(0, 3000, BIG):
            self.col.upsert(range(start, start + BIG), self.vectors(BIG))
        stop, errors = threading.Event(), []

        def read():
            try:
                while not stop.is_set():
                    rows = self.col.changes(0, 5000)
                    assert all(r[2] or len(r[3]) == DIM * 4 for r in rows)
            except Exception as e:
                errors.append(repr(e))

        def write():
            rng = np.random.default_rng(2)
            try:
                while not stop.is_set():
                    lo = int(rng.integers(0, 2500))
                    self.col.upsert(range(lo, lo + BIG), rng.standard_normal((BIG, DIM)).astype(np.float32))
            except Exception as e:
                errors.append(repr(e))

        threads = [threading.Thread(target=read), threading.Thread(target=write)]
        for t in threads:
            t.start()
        try:
            for _ in range(8):
                self.col.reclaim(force=True)
        finally:
            stop.set()
            for t in threads:
                t.join()
        self.assertEqual(errors, [])
        ref = Reference.from_sqlite(self.folder / "data.db", [], 3.0)
        self.assert_matches(self.col, ref)
        self.assert_matches(self.reopen(rebuild=True), ref)


class TestBackupAndReplica(Base):
    def setUp(self):
        super().setUp()
        a, b = self.vectors(BIG), self.vectors(SMALL)
        self.col.upsert(range(BIG), a)
        self.col.upsert(range(5000, 5000 + SMALL), b)
        self.col.delete(range(0, 30))
        self.ref = Reference([], 3.0)
        self.ref.upsert(range(BIG), a)
        self.ref.upsert(range(5000, 5000 + SMALL), b)
        self.ref.delete(range(0, 30))
        self.bk = self.tmp / "bk"

    def test_backup_carries_the_vectors(self):
        rep = self.db.backup("t", "c", self.bk)
        self.assertEqual(sorted(p.name for p in self.bk.iterdir()), ["data.db", "vectors_1.bin"])
        self.assertEqual(rep["seq"], self.col.store.seq)
        self.col.upsert(range(9000, 9000 + BIG), self.vectors(BIG))     # ghi sau bản sao lưu: không dính vào
        self.col.reclaim(force=True)
        self.db.drop("t", "c")
        col = self.db.restore("t", "c", self.bk)
        self.assert_matches(col, self.ref)

    def test_backup_missing_its_vectors_is_refused(self):
        self.db.backup("t", "c", self.bk)
        (self.bk / "vectors_1.bin").unlink()
        self.db.drop("t", "c")
        with self.assertRaisesRegex(BadRequest, "bản sao lưu hỏng"):
            self.db.restore("t", "c", self.bk)
        self.assertEqual(self.db.list("t"), [])

    def test_an_interrupted_backup_does_not_look_finished(self):
        with mock.patch.object(DB, "replace_file", side_effect=OSError("mất điện")):
            with self.assertRaises(OSError):
                self.db.backup("t", "c", self.bk)
        self.assertFalse((self.bk / "data.db").exists())

    def test_replica_receives_the_same_vectors(self):
        meta = self.col.meta
        copy = self.db.create("t", "copy", DIM, scale=3.0, replica_of="t/c", lineage=meta["lineage"])
        rows = self.col.changes(0, 10000)
        copy.store.apply([(rid, seq, deleted, None if deleted else np.frombuffer(vec, "<f4"),
                           None if deleted else np.frombuffer(cols, "<i4"), txt)
                          for rid, seq, deleted, vec, cols, txt in rows])
        self.assertTrue((copy.dir / "vectors_1.bin").exists())
        self.assertEqual(copy.changes(0, 10000), rows)


if __name__ == "__main__":
    unittest.main()
