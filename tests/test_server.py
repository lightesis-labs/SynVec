"""Kiểm tra cổng mạng: khoá, quyền, tách dự án, lỗi đầu vào, tìm qua mạng giống tìm trực tiếp,
sao lưu qua mạng, và bản sao ở "máy khác" (một máy chủ thứ hai chạy CPU) bắt kịp và trả kết quả giống hệt."""
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from synvec.client import Client, SynVecError  # noqa: E402
from synvec.server import hash_key, serve  # noqa: E402

GPU = None if os.environ.get("SYNVEC_TEST_GPU", "0") == "none" else int(os.environ.get("SYNVEC_TEST_GPU", "0"))
KEYS = {"a_admin": ("a", "admin"), "a_write": ("a", "write"), "a_read": ("a", "read"), "a_repl": ("a", "replicate"),
        "b_admin": ("b", "admin")}


def tenants(keys):
    out = {}
    for key, (tenant, role) in keys.items():
        out.setdefault(tenant, {"keys": {}})["keys"][hash_key(key)] = role
    return out


class Server:
    def __init__(self, cfg):
        got = threading.Event()

        def ready(httpd, db, followers):
            self.httpd, self.db, self.followers = httpd, db, followers
            got.set()

        self.thread = threading.Thread(target=serve, args=(cfg, ready), daemon=True)
        self.thread.start()
        if not got.wait(60):
            raise RuntimeError("máy chủ không khởi động")
        self.url = "http://127.0.0.1:%d" % self.httpd.server_address[1]

    def stop(self):
        self.httpd.shutdown()
        self.thread.join(60)


class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="synvec_srv_"))
        cls.leader = Server(dict(root=str(cls.tmp / "leader"), host="127.0.0.1", port=0, gpu=GPU,
                                 segment_rows=1000, snapshot_every_s=0, backup_dir=str(cls.tmp / "bk"),
                                 max_body_mb=4, tenants=tenants(KEYS)))
        cls.c = {k: Client(cls.leader.url, k) for k in KEYS}

    @classmethod
    def tearDownClass(cls):
        for c in cls.c.values():
            c.close()
        cls.leader.stop()
        shutil.rmtree(cls.tmp)

    def status(self, fn):
        with self.assertRaises(SynVecError) as e:
            fn()
        return e.exception.status

    def test_keys_roles_tenants(self):
        a, b = self.c["a_admin"], self.c["b_admin"]
        with Client(self.leader.url, "") as anon, Client(self.leader.url, "sai") as wrong:
            self.assertTrue(anon.health()["ok"])
            self.assertEqual(self.status(wrong.list), 401)
        req = urllib.request.Request(self.leader.url + "/v1/collections")
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        self.assertEqual(e.exception.code, 401)
        e.exception.close()
        a.create("roles", 4, ["g"], scale=1.0)
        self.assertEqual(self.status(lambda: self.c["a_write"].create("x", 4)), 403)
        self.assertEqual(self.status(lambda: self.c["a_read"].upsert("roles", [1], np.ones((1, 4)))), 403)
        self.assertEqual(self.status(lambda: self.c["a_read"].changes("roles", 0)), 403)
        self.assertEqual(self.status(lambda: self.c["a_repl"].upsert("roles", [1], np.ones((1, 4)))), 403)
        self.c["a_write"].upsert("roles", [1, 2], np.eye(4)[:2], {"g": [5, 6]})
        self.assertEqual(self.c["a_read"].search("roles", [1, 0, 0, 0], 1)[0]["id"], 1)
        self.assertEqual(self.c["a_repl"].changes("roles", 0)["seq"], 2)
        self.assertIn("roles", a.list())
        self.assertNotIn("roles", b.list())                                     # dự án b không thấy
        self.assertEqual(self.status(lambda: b.info("roles")), 404)
        self.assertEqual(self.status(lambda: b.search("roles", [1, 0, 0, 0])), 404)
        b.create("roles", 4)                                                    # cùng tên, khác dự án
        self.assertEqual(b.info("roles")["rows"], 0)
        self.assertEqual(self.status(lambda: a.create("roles", 4)), 400)
        self.assertEqual(self.status(lambda: a.create("bad name", 4)), 400)
        self.assertEqual(self.status(lambda: a.create("d0", 0)), 400)
        self.assertEqual(self.status(lambda: a.search("roles", [1, 0, 0])), 400)
        self.assertEqual(self.status(lambda: a.search("roles", [1, 0, 0, 0], filter={"zz": 1})), 400)
        self.assertEqual(self.status(lambda: a.call("POST", "/v1/collections/roles/nope", {})), 404)
        self.assertEqual(self.status(lambda: a.call("GET", "/v1/other")), 404)
        self.assertEqual(self.status(lambda: a.upsert("roles", [1], np.zeros((300000, 4)))), 413)
        raw = urllib.request.Request(self.leader.url + "/v1/collections/roles/search", data=b"{oops",
                                     method="POST", headers={"Authorization": "Bearer a_admin"})
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(raw)
        self.assertEqual(e.exception.code, 400)
        e.exception.close()
        self.assertEqual(a.delete("roles", [1, 1, 77])["deleted"], 1)
        a.drop("roles")
        self.assertNotIn("roles", a.list())
        self.assertIn("roles", b.list())

    def test_body_far_over_the_limit_still_gets_413(self):
        """Bên gửi đẩy hết thân gấp 10 lần giới hạn rồi mới đọc trả lời (như http.client): phải nhận được 413."""
        size = 40 << 20
        with socket.create_connection(self.leader.httpd.server_address[:2], timeout=20) as sock:
            sock.sendall(b"POST /v1/collections HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer a_admin\r\n"
                         b"Content-Length: %d\r\n\r\n" % size)
            for _ in range(size >> 20):
                sock.sendall(bytes(1 << 20))
            reply = sock.recv(4096)
        self.assertEqual(reply.split(b"\r\n")[0].split()[1], b"413", reply)

    def test_http_search_matches_direct_and_backup(self):
        a = self.c["a_admin"]
        rng = np.random.default_rng(5)
        v = rng.standard_normal((2500, 64)).astype(np.float32)
        a.create("kb", 64, ["nam"])
        a.upsert("kb", range(2500), v, {"nam": [2000 + i % 24 for i in range(2500)]})
        a.delete("kb", range(0, 2500, 10))
        col = self.leader.db.get("a", "kb")
        qs = rng.standard_normal((5, 64)).astype(np.float32)
        for flt in (None, {"nam": [2010, 2012]}):
            many = a.search_many("kb", qs, 7, flt)
            for q, got in zip(qs, many):
                want = col.search(q, 7, flt)
                self.assertEqual(got, want)
                self.assertEqual(a.search("kb", q, 7, flt), want)
        rep = a.backup("kb", "lan1")
        self.assertTrue((Path(rep["path"]) / "data.db").is_file())
        self.assertEqual(self.status(lambda: a.backup("kb", "lan1")), 400)          # trùng nhãn
        self.assertEqual(self.status(lambda: a.backup("kb", "../x")), 400)
        snap = a.snapshot("kb")
        self.assertEqual(snap["seq"], a.info("kb")["seq"])
        self.assertGreater(a.compact("kb")["dead_before"], 0)

    def test_replica_follows_and_matches(self):
        a = self.c["a_admin"]
        rng = np.random.default_rng(8)
        a.create("rep", 32, ["g"])
        a.upsert("rep", range(3000), rng.standard_normal((3000, 32)), {"g": [i % 4 for i in range(3000)]})
        follow = dict(leader=self.leader.url, key="a_repl", tenant="a", collections=["rep"], interval_s=0.05,
                      page=700)
        cfg = dict(root=str(self.tmp / "follower"), host="127.0.0.1", port=0, gpu=None, segment_rows=1000,
                   snapshot_every_s=0, tenants=tenants({"f_admin": ("a", "admin")}), follow=[follow])
        f = Server(cfg)
        fc = Client(f.url, "f_admin")
        try:
            def caught_up():
                end = time.time() + 60
                while time.time() < end:
                    try:
                        if fc.info("rep")["seq"] == a.info("rep")["seq"]:
                            return
                    except SynVecError:
                        pass
                    time.sleep(0.05)
                self.fail("bản sao không bắt kịp")

            caught_up()
            a.delete("rep", range(0, 3000, 3))
            a.upsert("rep", range(2900, 3100), rng.standard_normal((200, 32)), {"g": [9] * 200})
            caught_up()
            qs = rng.standard_normal((6, 32)).astype(np.float32)
            for flt in (None, {"g": 9}, {"g": [1, 2]}):
                self.assertEqual(fc.search_many("rep", qs, 10, flt), a.search_many("rep", qs, 10, flt))
            self.assertEqual(fc.info("rep")["rows"], a.info("rep")["rows"])
            self.assertEqual(self.status(lambda: fc.upsert("rep", [1], np.ones((1, 32)))), 400)  # chỉ đọc
        finally:
            fc.close()
            f.stop()
        a.upsert("rep", range(5000, 5100), rng.standard_normal((100, 32)))     # trong lúc bản sao tắt
        f = Server(cfg)
        fc = Client(f.url, "f_admin")
        try:
            self.assertEqual(f.db.get("a", "rep").recovery["method"], "snapshot")
            caught_up()
            self.assertEqual(fc.search("rep", qs[0], 10), a.search("rep", qs[0], 10))
        finally:
            fc.close()
            f.stop()


if __name__ == "__main__":
    unittest.main()
