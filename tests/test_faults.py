"""Một chỗ hỏng không được kéo theo chỗ khác: cấu hình sai, tên trùng thư mục, lỗi giữa lúc ghi chỉ mục,
tiến trình bị giết giữa lúc tạo/khôi phục, xoá khi còn người đọc, điểm hoà, đầu vào lạ qua mạng."""
import os
import shutil
import socket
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
import synvec  # noqa: E402
import synvec.collection as SC  # noqa: E402
from synvec import BadRequest, Database  # noqa: E402
from synvec.client import Client, SynVecError, b64  # noqa: E402
from synvec.store import Store  # noqa: E402
from reference import Reference, exact_scores  # noqa: E402
from synbit.cuda import CudaError  # noqa: E402
from test_server import Server, tenants  # noqa: E402

GPU = None if os.environ.get("SYNVEC_TEST_GPU", "0") == "none" else int(os.environ.get("SYNVEC_TEST_GPU", "0"))

# Chạy trong tiến trình con rồi chết giữa chừng (như mất điện / bị giết).
DIE = """
import os, sys
sys.path.insert(0, sys.argv[1])
from synvec import Database
import synvec.collection as SC
import synvec.database as DB
from synvec.store import Store

mode, root, backup = sys.argv[2:5]
db = Database(root, gpu=None, snapshot_every_s=0)
if mode == "create":
    Store.set_meta = lambda self, **values: os._exit(9)
    db.create("t", "new", 4)
elif mode == "restore_copy":
    def half(src, dst):
        data = open(src, "rb").read()
        with open(dst, "wb") as f:
            f.write(data[:len(data) // 2])
        os._exit(9)
    DB.shutil.copyfile = half
    db.restore("t", "c", backup)
elif mode == "restore_index":
    SC.Collection._open_index = lambda self: os._exit(9)
    db.restore("t", "c", backup)
sys.exit(1)
"""


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="synvec_fault_"))
        self.root = self.tmp / "db"
        self.db = self.open()
        self.rng = np.random.default_rng(7)

    def tearDown(self):
        if self.db is not None:
            self.db.close()
        shutil.rmtree(self.tmp)

    def open(self, gpu=GPU):
        return Database(self.root, gpu=gpu, snapshot_every_s=0, segment_rows=256)

    def reopen(self):
        self.db.close()
        self.db = None
        self.db = self.open()
        return self.db

    def vectors(self, n, dim=8):
        return self.rng.standard_normal((n, dim)).astype(np.float32)


class TestBadSettings(Base):
    def test_create_rejects_settings_that_would_break_later(self):
        bad = [dict(scale=0), dict(scale=-1.0), dict(scale="x"), dict(scale=float("nan")), dict(scale=float("inf")),
               dict(scale=1e-60), dict(scale=True), dict(segment_rows=-5), dict(segment_rows=0),
               dict(segment_rows=2 ** 62), dict(segment_rows="9"), dict(dim=True), dict(normalize="false"),
               dict(columns="ab"), dict(columns=5)]
        for extra in bad:
            with self.subTest(extra=extra):
                args = dict(dim=4)
                args.update(extra)
                with self.assertRaises(BadRequest):
                    self.db.create("t", "x", **args)
                self.assertEqual(self.db.list("t"), [])
                self.assertFalse((self.root / "t" / "x").exists())

    def test_one_broken_collection_does_not_stop_the_others(self):
        self.db.create("t", "good", 8).upsert([1], self.vectors(1))
        self.db.create("t", "bad", 8).upsert([1], self.vectors(1))
        self.db.close()
        self.db = None
        (self.root / "t" / "bad" / "data.db").write_bytes(b"not a database" * 100)
        self.db = self.open()
        self.assertEqual(self.db.get("t", "good").info()["rows"], 1)
        self.assertEqual(self.db.list("t"), ["bad", "good"])
        with self.assertRaisesRegex(RuntimeError, "bad"):
            self.db.get("t", "bad")
        with self.assertRaisesRegex(BadRequest, "đã có"):
            self.db.create("t", "bad", 8)
        self.db.drop("t", "bad")                    # người quản trị dọn được bộ hỏng
        self.assertEqual(self.db.list("t"), ["good"])
        self.db.create("t", "bad", 8)


class TestForeignFiles(Base):
    def test_folders_synvec_did_not_make_are_left_alone(self):
        self.db.create("t", "c", 4)
        mine = self.root / "bk" / "monday"
        mine.mkdir(parents=True)
        (mine / "notes.txt").write_text("giữ lại", encoding="utf-8")
        with self.assertRaisesRegex(BadRequest, "không phải của bộ sưu tập"):
            self.db.create("bk", "monday", 4)
        self.reopen()
        self.assertEqual((mine / "notes.txt").read_text(encoding="utf-8"), "giữ lại")

    def test_restoring_something_that_is_not_a_backup(self):
        other = self.tmp / "other"
        other.mkdir()
        Store(other / "data.db").close()            # SQLite hợp lệ nhưng không có thông số bộ sưu tập
        with self.assertRaisesRegex(BadRequest, "chưa có cấu hình"):
            self.db.restore("t", "c", other)
        self.assertEqual(self.db.list("t"), [])
        self.assertFalse((self.root / "t").exists())

    def test_create_and_drop_many_times(self):
        for _ in range(150):
            self.db.create("t", "c", 4).upsert([1], self.vectors(1, 4))
            self.db.drop("t", "c")
        self.assertEqual(list(self.root.glob("t*")), [])


class TestBusyFiles(Base):
    """Windows: phần mềm quét giữ tệp vừa ghi vài mili giây, os.replace báo PermissionError."""

    def test_a_briefly_held_file_is_retried(self):
        real, calls = os.replace, []

        def busy(src, dst):
            calls.append(Path(dst).name)
            if calls.count(Path(dst).name) <= 3:
                raise PermissionError(13, "Access is denied")
            real(src, dst)

        with mock.patch.object(os, "replace", busy):
            col = self.db.create("t", "c", 4)
            col.upsert([1], self.vectors(1, 4))
            col.snapshot()
            self.db.drop("t", "c")
        self.assertEqual(sorted(set(calls)), ["data.db", "data.dropped", "snapshot.bin"])
        self.assertEqual(list(self.root.glob("t*")), [])

    def test_a_file_held_for_good_is_still_an_error(self):
        col = self.db.create("t", "c", 4)
        col.upsert([1], self.vectors(1, 4))
        with mock.patch.object(os, "replace", side_effect=PermissionError(13, "Access is denied")), \
                mock.patch.object(SC, "BUSY_WAIT_S", 0.05):
            with self.assertRaises(PermissionError):
                col.snapshot()
        self.assertEqual(col.search(self.vectors(1, 4))[0]["id"], 1)


class TestNames(Base):
    def test_names_differing_only_in_case_never_share_a_folder(self):
        col = self.db.create("t", "kb", 4)
        col.upsert([1, 2], self.vectors(2, 4))
        for tenant, name, dim in (("t", "KB", 8), ("t", "Kb", 4), ("T", "other", 4)):
            with self.subTest(name=(tenant, name)), self.assertRaises(BadRequest):
                self.db.create(tenant, name, dim)
        bk = self.tmp / "bk"
        self.db.backup("t", "kb", bk)
        with self.assertRaises(BadRequest):
            self.db.restore("t", "KB", bk)
        self.db = self.reopen()
        self.assertEqual((self.db.get("t", "kb").info()["rows"], self.db.get("t", "kb").dim), (2, 4))

    def test_dropping_the_last_collection_frees_the_name_in_any_case(self):
        self.db.create("t", "kb", 4)
        self.db.drop("t", "kb")
        self.db.create("T", "KB", 4)
        self.reopen()
        self.assertEqual(self.db.list("T"), ["KB"])

    def test_names_the_file_system_cannot_hold(self):
        for name in ("nl\n", "NUL", "con", "Lpt1", "a.b", ""):
            with self.subTest(name=name), self.assertRaises(BadRequest):
                self.db.create("t", name, 4)
        self.db.create("t", "ok", 4, ["con", "nul"])        # tên cột không thành tên tệp


class TestIndexFailure(Base):
    """SQLite đã ghi bền nhưng chỉ mục hỏng giữa chừng: chỉ mục phải theo lại SQLite, không trả kết quả thiếu."""

    def assert_matches_store(self, col):
        ref = Reference.from_sqlite(col.dir / "data.db", col.columns, col.scale)
        for q in self.vectors(5):
            want = ref.search(q, 300)
            got = col.search(q, 300)
            self.assertEqual([h["id"] for h in got], [i for i, _ in want])
        self.assertEqual(col.info()["rows"], len(ref.rows))

    def fill(self):
        col = self.db.create("t", "c", 8, scale=1.0)
        col.upsert(range(256), self.vectors(256))           # đoạn đầu đầy
        col.snapshot()
        return col

    def test_disk_full_while_adding_a_segment(self):
        col = self.fill()

        def full(*a, **k):
            raise OSError(28, "No space left on device")

        with mock.patch.object(SC.Segment, "__init__", full):
            with self.assertRaises(OSError):
                col.upsert([5, 1000], self.vectors(2))      # ghi đè một id và thêm một id
            with self.assertRaises(OSError):                # còn hỏng thì báo lỗi, không trả kết quả thiếu
                col.search(self.vectors(1)[0], 3)
        col.upsert([2000], self.vectors(1))
        self.assertEqual(col.info()["rows"], 258)
        self.assert_matches_store(col)
        col = self.reopen().get("t", "c")
        self.assertEqual(col.info()["rows"], 258)
        self.assert_matches_store(col)

    def test_stale_index_is_never_snapshotted(self):
        col = self.fill()
        with mock.patch.object(SC.Segment, "__init__", side_effect=OSError(28, "full"), autospec=True):
            with self.assertRaises(OSError):
                col.upsert([1000], self.vectors(1))
        col.close()                                         # đóng êm ngay sau lỗi
        col = self.reopen().get("t", "c")
        self.assertEqual(col.info()["rows"], 257)
        self.assert_matches_store(col)

    def test_growing_the_last_segment_fails(self):
        col = self.db.create("t", "c", 8, scale=1.0, segment_rows=4096)
        col.upsert(range(256), self.vectors(256))
        with mock.patch.object(SC, "open", side_effect=OSError(28, "No space left on device"), create=True):
            with self.assertRaises(OSError):                # tệp vector không nới được
                col.upsert([1000], self.vectors(1))
        self.assertIsNotNone(col.info()["stale"])
        self.assert_matches_store(col)
        self.assertIsNone(col.info()["stale"])
        self.assertEqual(col.info()["rows"], 257)

    def test_compaction_that_runs_out_of_disk_leaves_no_files_behind(self):
        col = self.db.create("t", "c", 8, scale=1.0)
        col.upsert(range(600), self.vectors(600))
        col.delete(range(0, 600, 2))
        files = sorted(p.name for p in col.dir.glob("vec_*"))
        real, made = SC.Segment.__init__, []

        def full(seg, path, *a, **k):
            made.append(path)
            if len(made) == 2:                              # đoạn thứ hai của thế hệ mới không còn chỗ
                path.write_bytes(bytes(64))
                raise OSError(28, "No space left on device")
            real(seg, path, *a, **k)

        with mock.patch.object(SC.Segment, "__init__", full):
            with self.assertRaises(OSError):
                col.compact()
        self.assertEqual(sorted(p.name for p in col.dir.glob("vec_*")), files)
        self.assertIsNone(col.info()["stale"])
        self.assert_matches_store(col)
        col.compact()
        self.assert_matches_store(col)
        self.assertEqual(col.info()["dead"], 0)

    @unittest.skipIf(GPU is None, "cần card")
    def test_card_memory_runs_out_while_placing(self):
        col = self.db.create("t", "c", 8, scale=1.0)
        real, calls = self.db.gpu.alloc, []

        def flaky(nbytes):
            calls.append(nbytes)
            if len(calls) == 2:
                raise CudaError("CUDA_ERROR_OUT_OF_MEMORY")
            return real(nbytes)

        with mock.patch.object(self.db.gpu, "alloc", flaky):
            col.upsert([1], self.vectors(1))                # không lên được card thì chép tạm theo câu hỏi
            col.upsert([2], self.vectors(1))
            self.assertEqual(col.info()["resident_segments"], 0)
            self.assertEqual(self.db.gpu_used, 0)
            self.assert_matches_store(col)

    @unittest.skipIf(GPU is None, "cần card")
    def test_copy_to_card_fails_after_commit(self):
        col = self.fill()
        with mock.patch.object(self.db.kern, "scatter_i32", side_effect=CudaError("lost")):
            with self.assertRaises(CudaError):
                col.delete([3])
        self.assertNotIn(3, [h["id"] for h in col.search(self.vectors(1)[0], 300)])
        self.assert_matches_store(col)


class TestKilled(Base):
    def seed(self):
        col = self.db.create("t", "c", 4, scale=3.0)
        col.upsert(range(1000), self.vectors(1000, 4))
        self.db.create("t", "other", 4)
        backup = self.tmp / "bk"
        self.db.backup("t", "c", backup)
        lineage = col.meta["lineage"]
        col.upsert(range(1000, 2000), self.vectors(1000, 4))
        self.db.drop("t", "c")
        self.db.close()
        self.db = None
        return backup, lineage

    def die(self, mode, backup):
        r = subprocess.run([sys.executable, "-c", DIE, str(HERE.parent), mode, str(self.root), str(backup)],
                           capture_output=True, text=True, errors="replace")
        self.assertEqual(r.returncode, 9, r.stderr)

    def test_killed_during_create_or_restore(self):
        backup, lineage = self.seed()
        for mode in ("create", "restore_copy"):
            with self.subTest(mode=mode):
                self.die(mode, backup)
                self.db = self.open()
                self.assertEqual(self.db.list("t"), ["other"])      # chưa xong thì coi như chưa có
                self.db.close()
                self.db = None
        self.die("restore_index", backup)
        self.db = self.open()
        col = self.db.get("t", "c")                                 # dữ liệu đã đủ: mở được và đã đổi mã dòng
        self.assertEqual(col.info()["rows"], 1000)
        self.assertNotEqual(col.meta["lineage"], lineage)


class TestDropWithReaders(Base):
    def test_drop_waits_for_a_replica_that_is_reading(self):
        col = self.db.create("t", "c", 8, scale=1.0)
        col.upsert(range(50), self.vectors(50))
        reading, release, got, errors = threading.Event(), threading.Event(), [], []
        real = Store.changes

        def slow(store, since, limit, conn=None):
            rows = real(store, since, limit, conn)
            reading.set()
            release.wait(30)
            return rows

        def read():
            try:
                got.append(len(col.changes(0, 100)))
            except Exception as e:
                errors.append(repr(e))

        def drop():
            try:
                self.db.drop("t", "c")
            except Exception as e:
                errors.append(repr(e))

        with mock.patch.object(Store, "changes", slow):
            reader = threading.Thread(target=read)
            reader.start()
            self.assertTrue(reading.wait(30))
            dropper = threading.Thread(target=drop)
            dropper.start()
            dropper.join(0.5)
            release.set()
            reader.join(30)
            dropper.join(30)
        self.assertEqual((errors, got), ([], [50]))
        self.assertFalse((self.root / "t").exists())
        with self.assertRaisesRegex(BadRequest, "đã đóng"):
            col.changes(0, 100)
        self.assertEqual(self.db.create("t", "c", 8).info()["rows"], 0)


class TestExactScores(unittest.TestCase):
    def test_every_batch_shape_sums_dimension_by_dimension(self):
        rng = np.random.default_rng(3)
        for dim in (1, 3, 9, 130, 768, 1024):
            for m in (1, 2, 3, 31, 32, 33, 65, 200):
                rows = (rng.standard_normal((m, dim)) * 10.0 ** rng.integers(-3, 4, (m, dim))).astype(np.float32)
                q = rng.standard_normal(dim).astype(np.float32)
                got = SC.exact_dot(rows, q.astype(np.float64))
                self.assertEqual(got.tolist(), exact_scores(rows, q).tolist(), (dim, m))


class TestTies(Base):
    def test_identical_vectors_are_ordered_by_id_everywhere(self):
        v = self.vectors(1, 768)[0]
        col = self.db.create("t", "c", 768, scale=3.0)
        col.upsert(range(1, 40), np.tile(v, (39, 1)))
        answers = []
        for q in self.vectors(10, 768):
            hits = col.search(q, 11)
            self.assertEqual([h["id"] for h in hits], list(range(1, 12)))
            self.assertEqual(len({h["score"] for h in hits}), 1)
            ref = Reference([], 3.0)
            ref.upsert(range(1, 40), np.tile(v, (39, 1)))
            self.assertEqual([(h["id"], h["score"]) for h in hits], ref.search(q, 11))
            answers.append((q, hits))
        col.delete([1])
        col.compact()
        for q, hits in answers:
            self.assertEqual(col.search(q, 10), hits[1:])

    def test_answer_does_not_depend_on_how_rows_are_split(self):
        v = self.vectors(3000, 96)
        v[1::3] = v[0]                                      # nhiều hàng trùng nhau
        queries = self.vectors(30, 96)
        seen = []
        for i, seg_rows in enumerate((4096, 1000, 7)):
            col = self.db.create("t", f"s{i}", 96, scale=3.0, segment_rows=seg_rows)
            col.upsert(range(400), v[:400])
            seen.append([col.search(q, 20) for q in queries])
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[0], seen[2])


class TestLeftoversOfTheOnlyCollection(Base):
    """Bị giết giữa lúc tạo / khôi phục / xoá bộ sưu tập duy nhất của dự án: phải mở được ngay lần đầu."""

    def test_the_server_starts_on_the_first_try(self):
        self.db.close()
        self.db = None
        for leftover in ("data.new", "data.dropped"):
            with self.subTest(leftover=leftover):
                folder = self.root / "solo" / "c"
                folder.mkdir(parents=True)
                (folder / leftover).write_bytes(b"x")
                self.db = self.open()
                self.assertEqual(self.db.list("solo"), [])
                self.assertFalse((self.root / "solo").exists())
                self.db.close()
                self.db = None

    def test_a_failed_start_releases_the_folder(self):
        self.db.close()
        self.db = None
        with mock.patch.object(Database, "_tidy", side_effect=OSError("hỏng")):
            try:
                self.open()
            except OSError as e:
                kept = e                    # giữ traceback: khoá không được nhờ bộ thu gom mới nhả
        self.db = self.open()
        self.assertEqual(str(kept), "hỏng")


class TestValues(Base):
    def test_normalizing_very_large_and_very_small_vectors(self):
        col = self.db.create("t", "c", 4, normalize=True, scale=1.0)
        col.upsert([1, 2], np.array([[1e20, 1e20, 0, 0], [0, 0, 1e-30, 0]], np.float32))
        for rid, q in ((1, [1, 1, 0, 0]), (2, [0, 0, 1, 0])):
            with self.subTest(id=rid):
                hit = col.search(q, k=1)[0]
                self.assertEqual(hit["id"], rid)
                self.assertAlmostEqual(hit["score"], 1.0, places=6)

    def test_a_first_batch_too_small_to_scale_is_refused_and_writes_nothing(self):
        col = self.db.create("t", "c", 4)
        with self.assertRaises(BadRequest):
            col.upsert([1], np.full((1, 4), 1e-40, np.float32))
        self.assertEqual((col.scale, col.info()["rows"], col.store.seq), (None, 0, 0))

    def test_search_takes_exactly_one_vector(self):
        col = self.db.create("t", "c", 4)
        col.upsert([1], self.vectors(1, 4))
        with self.assertRaises(BadRequest):
            col.search(self.vectors(2, 4))
        self.assertIs(synvec.Unavailable, SC.Unavailable)


class TestOddRequests(unittest.TestCase):
    def test_bad_input_is_a_client_error(self):
        tmp = Path(tempfile.mkdtemp(prefix="synvec_fault_net_"))
        server = Server(dict(root=str(tmp / "db"), host="127.0.0.1", port=0, gpu=GPU, snapshot_every_s=0, socket_timeout_s=1,
                             tenants=tenants({"adm": ("t", "admin"), "rep": ("t", "replicate")})))
        client, replica = Client(server.url, "adm"), Client(server.url, "rep")
        try:
            client.create("kb", 4, columns=["g"], scale=1.0)
            client.upsert("kb", [1], [[1, 0, 0, 0]], columns={"g": [1]})
            one = [1, 0, 0, 0]
            search, upsert, col = "/v1/collections/kb/search", "/v1/collections/kb/upsert", "/v1/collections"
            cases = [(search, dict(vector=one, filter=[1])), (search, dict(vector=one, filter="g")),
                     (search, dict(vector=one, filter=[])), (search, dict(vector=[10 ** 400, 0, 0, 0])),
                     (upsert, dict(ids=[5, 6], vectors=[one, one], columns={"g": [1]})),
                     (upsert, dict(ids=[5], vectors=[one], columns={"g": [1, 2, 3]})),
                     (upsert, dict(ids=[5], vectors=[one], columns={"g": "1"})),
                     (upsert, dict(ids=[5], vectors=[one], columns=[1])),
                     (upsert, dict(ids=[5], vectors=[one], columns="g")),
                     (upsert, dict(rows=[dict(id=5, vector=one, columns=["g"])])),
                     (upsert, dict(rows=[dict(id=5, vector=one, columns=0)])),
                     (col, dict(name="s", dim=4, normalize="false")), (col, dict(name="s", dim=4, columns="ab"))]
            for path, body in cases:
                with self.subTest(body=body):
                    with self.assertRaises(SynVecError) as cm:
                        client.call("POST", path, body)
                    self.assertEqual(cm.exception.status, 400, str(cm.exception))
            for q in ("since=" + "9" * 30, "since=-1", "since=abc"):
                with self.subTest(q=q), self.assertRaises(SynVecError) as cm:
                    replica.call("GET", "/v1/collections/kb/changes?" + q)
                self.assertEqual(cm.exception.status, 400, str(cm.exception))
            self.assertEqual((client.info("kb")["rows"], client.list()), (1, ["kb"]))

            client.create("empty", 4)
            self.assertEqual(client.call("POST", "/v1/collections/empty/upsert",
                                         dict(ids=[], vectors=[]))["written"], 0)
            for body in (dict(vector=[1, 0]), dict(vector=one, filter=[1])):
                with self.subTest(empty=body), self.assertRaises(SynVecError) as cm:
                    client.call("POST", "/v1/collections/empty/search", body)
                self.assertEqual(cm.exception.status, 400, str(cm.exception))

            none = np.empty((0, 4), np.float32)          # lô rỗng qua thư viện (gửi vectors_b64 = "")
            self.assertEqual(client.upsert("kb", [], none)["written"], 0)
            self.assertEqual(client.search_many("kb", none), [])
            packed = lambda n: b64(np.ones((n, 4), np.float32))
            for body in (dict(vector_b64=packed(0)), dict(vector_b64=packed(2)), dict(vector=one, refine="false"),
                         dict(vector=one, k=True)):
                with self.subTest(body=body), self.assertRaises(SynVecError) as cm:
                    client.call("POST", search, body)
                self.assertEqual(cm.exception.status, 400, str(cm.exception))

            # khai thân dài mà không gửi: không được treo kết nối mãi
            with socket.create_connection(("127.0.0.1", server.httpd.server_address[1]), timeout=20) as sock:
                sock.sendall(b"POST /v1/collections/kb/search HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer adm\r\n"
                             b"Content-Length: 100\r\n\r\n")
                reply = b""
                while chunk := sock.recv(4096):
                    reply += chunk
            self.assertEqual(reply.split(b"\r\n")[0].split()[1], b"408", reply)
            self.assertEqual(reply.count(b"HTTP/1.1"), 1, reply)

            # thân gửi chia khúc (không có Content-Length) không được đọc lẫn thành yêu cầu kế tiếp
            with socket.create_connection(("127.0.0.1", server.httpd.server_address[1]), timeout=20) as sock:
                sock.sendall(b"POST /v1/collections/kb/search HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer adm\r\n"
                             b"Transfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n")
                reply = b""
                while chunk := sock.recv(4096):
                    reply += chunk
            self.assertEqual(reply.split(b"\r\n")[0].split()[1], b"411", reply)
            self.assertEqual(reply.count(b"HTTP/1.1"), 1, reply)
        finally:
            client.close()
            replica.close()
            server.stop()
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
