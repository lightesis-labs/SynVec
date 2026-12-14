"""Các góc dễ sai: xoá/đóng khi còn người dùng, ảnh chụp đồng thời, khôi phục hỏng, đầu vào lạ,
yêu cầu mạng xấu, và bản sao khi máy nguồn bị tạo lại hoặc lùi về bản sao lưu cũ."""
import os
import shutil
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from synvec import BadRequest, Database  # noqa: E402
from synvec.client import Client  # noqa: E402
from synvec.server import Follower, serve  # noqa: E402
from test_server import Server, tenants  # noqa: E402

GPU = None if os.environ.get("SYNVEC_TEST_GPU", "0") == "none" else int(os.environ.get("SYNVEC_TEST_GPU", "0"))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="synvec_edge_"))
        self.db = Database(self.tmp / "db", gpu=GPU, snapshot_every_s=0, segment_rows=600)
        self.col = self.db.create("t", "c", 16, ["g"], scale=1.0)
        self.rng = np.random.default_rng(2)

    def tearDown(self):
        self.db.close()
        shutil.rmtree(self.tmp)

    def vectors(self, n):
        return self.rng.standard_normal((n, 16)).astype(np.float32)


class TestLifecycle(Base):
    def test_dropped_collection_refuses_work(self):
        col = self.col
        col.upsert(range(10), self.vectors(10))
        self.db.drop("t", "c")
        for call in (lambda: col.upsert([1], self.vectors(1)), lambda: col.delete([1]),
                     lambda: col.search(self.vectors(1)[0], 3), col.snapshot, col.compact):
            with self.assertRaisesRegex(BadRequest, "đã đóng"):
                call()

    def test_crash_after_last_segment_grew_keeps_the_snapshot(self):
        col = self.col
        col.upsert(range(100), self.vectors(100))           # đoạn cuối còn nhỏ
        col.snapshot()
        col.upsert(range(100, 500), self.vectors(400))      # tệp vector lớn lên sau ảnh chụp
        q = self.vectors(1)[0]
        want = col.search(q, 20)
        col.close(snapshot=False)                           # như sập: không kịp chụp lại
        self.db.close()
        self.db = Database(self.tmp / "db", gpu=GPU, snapshot_every_s=0, segment_rows=600)
        col = self.db.get("t", "c")
        self.assertEqual((col.recovery["method"], col.recovery["replayed"]), ("snapshot", 400))
        self.assertEqual(col.search(q, 20), want)

    def test_snapshots_compaction_and_writes_together(self):
        col = self.col
        col.upsert(range(3000), self.vectors(3000))
        col.delete(range(0, 3000, 2))
        errors, stop = [], threading.Event()

        def loop(work):
            try:
                while not stop.is_set():
                    work()
            except Exception as e:          # báo lỗi về luồng chính
                errors.append(repr(e))

        rng = np.random.default_rng(3)
        writer = lambda: col.upsert(rng.choice(4000, 50, replace=False), rng.standard_normal((50, 16)))  # noqa: E731
        threads = [threading.Thread(target=loop, args=(w,)) for w in (col.snapshot, col.snapshot, writer)]
        for t in threads:
            t.start()
        try:
            for _ in range(6):
                col.compact()
        finally:
            stop.set()
            for t in threads:
                t.join()
        self.assertEqual(errors, [])
        col.snapshot()
        live = col.info()["rows"]
        self.db.close()
        self.db = Database(self.tmp / "db", gpu=GPU, snapshot_every_s=0, segment_rows=600)
        col = self.db.get("t", "c")
        self.assertEqual((col.recovery["method"], col.info()["rows"]), ("snapshot", live))

    def test_data_folder_has_one_owner(self):
        with self.assertRaisesRegex(BadRequest, "đang được mở"):
            Database(self.tmp / "db", gpu=None, snapshot_every_s=0)
        self.db.close()
        self.db = Database(self.tmp / "db", gpu=GPU, snapshot_every_s=0)      # đóng rồi thì mở lại được
        self.assertEqual(self.db.list("t"), ["c"])

    def test_failed_restore_can_be_retried(self):
        self.col.upsert(range(20), self.vectors(20))
        good = self.tmp / "good"
        self.db.backup("t", "c", good)
        bad = self.tmp / "bad"
        bad.mkdir()
        (bad / "data.db").write_bytes(b"khong phai sqlite" * 100)
        with self.assertRaises(Exception):
            self.db.restore("t", "r", bad)
        self.assertEqual(self.db.restore("t", "r", good).info()["rows"], 20)

    def test_odd_inputs_rejected(self):
        v = self.vectors(1)
        for call in (lambda: self.col.upsert([1.5], v), lambda: self.col.upsert([True], v),
                     lambda: self.col.upsert(["7"], v), lambda: self.col.delete([2.5]),
                     lambda: self.col.search(v[0], 3, {"g": [1, 2, 3]}),
                     lambda: self.col.search(v[0], 3, {"g": [0.5, 2]}),
                     lambda: self.col.search(v[0], 3, {"g": "1"})):
            with self.assertRaises(BadRequest):
                call()
        self.col.upsert(np.arange(3), self.vectors(3), [{"g": 1}] * 3)          # số nguyên NumPy vẫn dùng được
        self.assertEqual(len(self.col.search(v[0], 5, {"g": [-10 ** 30, 10 ** 30]})), 3)


class TestManyConnections(unittest.TestCase):
    def test_a_burst_of_agents_can_connect(self):
        """40 agent cùng nối tới trong lúc máy chủ chưa kịp nhận: kết nối phải nằm chờ, không bị từ chối."""
        tmp = Path(tempfile.mkdtemp(prefix="synvec_burst_"))
        got, seen = threading.Event(), {}

        def ready(httpd, db, followers):                    # chạy trước serve_forever: chưa ai nhận kết nối
            socks = []
            try:
                for _ in range(40):
                    socks.append(socket.create_connection(httpd.server_address[:2], timeout=0.3))
            except OSError as e:
                seen["error"] = repr(e)
            seen["connected"], seen["httpd"] = len(socks), httpd
            for s in socks:
                s.close()
            got.set()

        cfg = dict(root=str(tmp / "db"), host="127.0.0.1", port=0, gpu=None, snapshot_every_s=0)
        thread = threading.Thread(target=serve, args=(cfg, ready), daemon=True)
        thread.start()
        try:
            self.assertTrue(got.wait(60))
            self.assertEqual((seen["connected"], seen.get("error")), (40, None))
        finally:
            seen["httpd"].shutdown()
            thread.join(60)
            shutil.rmtree(tmp)


class TestNetworkEdges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="synvec_net_"))
        keys = {"adm": ("a", "admin"), "rep": ("a", "replicate")}
        cls.server = Server(dict(root=str(cls.tmp / "leader"), host="127.0.0.1", port=0, gpu=None, snapshot_every_s=0,
                                 backup_dir=str(cls.tmp / "bk"), tenants=tenants(keys)))
        cls.c = Client(cls.server.url, "adm")

    @classmethod
    def tearDownClass(cls):
        cls.c.close()
        cls.server.stop()
        shutil.rmtree(cls.tmp)

    def status_line(self, *headers):
        """Gửi chỉ phần đầu yêu cầu (không gửi thân) và đọc dòng trả lời; treo quá 5 giây là lỗi."""
        host, port = self.server.httpd.server_address[:2]
        with socket.create_connection((host, port), timeout=5) as s:
            head = "\r\n".join(["POST /v1/collections HTTP/1.1", "Host: x", *headers, "", ""])
            s.sendall(head.encode())
            return s.recv(200).split(b"\r\n")[0]

    def test_no_body_is_read_before_the_key_is_checked(self):
        self.assertIn(b"401", self.status_line("Content-Length: 200000000"))
        self.assertIn(b"401", self.status_line("Authorization: Bearer sai", "Content-Length: 1000"))

    def test_bad_length_does_not_hang(self):
        for value in ("-1", "abc"):
            self.assertIn(b"400", self.status_line("Authorization: Bearer adm", f"Content-Length: {value}"))

    def test_changes_limit_stays_bounded(self):
        self.c.create("lim", 4, scale=1.0)
        self.c.upsert("lim", range(30), np.ones((30, 4)))
        with Client(self.server.url, "rep") as rep:
            for limit in (-1, 0):
                self.assertEqual(len(rep.changes("lim", 0, limit)["changes"]), 1)

    def follower(self, name):
        db = Database(self.tmp / f"f_{name}", gpu=None, snapshot_every_s=0)
        self.addCleanup(db.close)
        spec = dict(leader=self.server.url, key="rep", tenant="a", collections=[name])
        f = Follower(db, spec, threading.Event())
        self.addCleanup(f.client.close)
        return db, f

    def test_replica_stops_when_source_is_recreated(self):
        v = np.eye(4, dtype=np.float32)
        self.c.create("again", 4, scale=1.0)
        self.c.upsert("again", [1, 2], v[:2])
        db, f = self.follower("again")
        self.assertEqual(f.sync_once(), 2)
        self.c.drop("again")
        self.c.create("again", 4, scale=1.0)
        self.c.upsert("again", [7, 8, 9], v[:3])
        with self.assertRaisesRegex(BadRequest, "nguồn"):
            f.sync_once()
        self.assertEqual(sorted(h["id"] for h in db.get("a", "again").search(v[0], 10)), [1, 2])

    def test_replica_stops_when_source_is_restored_from_backup(self):
        v = np.eye(4, dtype=np.float32)
        self.c.create("back", 4, scale=1.0)
        self.c.upsert("back", [1], v[:1])
        self.c.backup("back", "old")
        self.c.upsert("back", [2], v[1:2])
        db, f = self.follower("back")
        self.assertEqual(f.sync_once(), 2)
        self.c.drop("back")
        self.server.db.restore("a", "back", self.tmp / "bk" / "a" / "back" / "old")
        self.c.upsert("back", [3, 4], v[2:4])              # seq vượt bản sao: trước đây chép tiếp và lệch âm thầm
        with self.assertRaisesRegex(BadRequest, "nguồn"):
            f.sync_once()


if __name__ == "__main__":
    unittest.main()
