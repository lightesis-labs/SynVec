"""Kiểm tra cổng mạng: khoá, quyền, tách dự án, lỗi đầu vào, tìm qua mạng giống tìm trực tiếp,
sao lưu qua mạng, và bản sao ở "máy khác" (một máy chủ thứ hai chạy CPU) bắt kịp và trả kết quả giống hệt."""
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from synvec.client import Client, SynVecError  # noqa: E402
from synvec.server import check_config, hash_key, serve  # noqa: E402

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
        self.url = "%s://127.0.0.1:%d" % (self.httpd.scheme, self.httpd.server_address[1])

    def connect(self, timeout=20):
        return socket.create_connection(self.httpd.server_address[:2], timeout=timeout)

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


def read_all(sock):
    """Mọi byte máy chủ gửi cho tới khi nó đóng kết nối."""
    data = b""
    while True:
        try:
            chunk = sock.recv(1 << 16)
        except ConnectionError:
            return data
        if not chunk:
            return data
        data += chunk


def request(method, path, headers=(), body=b"", version="HTTP/1.1", key="a_admin"):
    lines = [f"{method} {path} {version}", "Host: x", *([f"Authorization: Bearer {key}"] if key else []), *headers]
    if body and not any(h.lower().startswith("content-length") for h in headers):
        lines.append(f"Content-Length: {len(body)}")
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body


def read_response(sock):
    """Đúng một câu trả lời (đầu + Content-Length byte thân), không đợi máy chủ đóng."""
    data = b""
    while True:
        head, gap, body = data.partition(b"\r\n\r\n")
        if gap and len(body) >= int(re.search(rb"Content-Length: (\d+)", head).group(1)):
            return data
        chunk = sock.recv(1 << 16)
        if not chunk:
            return data
        data += chunk


def statuses(data):
    return [int(m) for m in re.findall(rb"HTTP/1\.1 (\d{3}) ", data)]


class Running(unittest.TestCase):
    """Một máy chủ chạy CPU cho mỗi lớp kiểm thử; EXTRA ghi đè cấu hình."""
    EXTRA = {}

    @classmethod
    def config(cls):
        return dict(root=str(cls.tmp / "data"), host="127.0.0.1", port=0, gpu=None, snapshot_every_s=0,
                    tenants=tenants(KEYS), **cls.EXTRA)

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="synvec_wire_"))
        cls.server = Server(cls.config())

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()
        shutil.rmtree(cls.tmp)

    def talk(self, payload, half_close=True):
        with self.server.connect() as sock:
            sock.sendall(payload)
            if half_close:
                sock.shutdown(socket.SHUT_WR)
            return read_all(sock)


class TestHttpParsing(Running):
    EXTRA = dict(max_body_mb=1)

    def test_malformed_heads_are_refused_and_the_connection_closed(self):
        follow = request("GET", "/v1/health")                   # yêu cầu nối sau không được xử lý
        cases = {
            "dòng gập": (request("GET", "/v1/collections", ["X-A: 1", " gap"]), 400),
            "cách trước ':'": (request("GET", "/v1/collections", ["Content-Length : 0"]), 400),
            "thiếu ':'": (request("GET", "/v1/collections", ["khong-co-dau"]), 400),
            "xuống dòng trần": (request("GET", "/v1/collections", ["X-A: 1\nX-B: 2"]), 400),
            "hai Content-Length": (request("POST", "/v1/collections", ["Content-Length: 2", "Content-Length: 3"]), 400),
            "Content-Length lạ": (request("POST", "/v1/collections", ["Content-Length: +2"]), 400),
            "Content-Length khổng lồ": (request("POST", "/v1/collections", ["Content-Length: " + "9" * 40]), 400),
            "thân chia khúc": (request("POST", "/v1/collections", ["Transfer-Encoding: chunked"]), 411),
            "dòng yêu cầu sai": (b"GET /v1/health\r\n\r\n", 400),
            "HTTP/2": (request("GET", "/v1/health", version="HTTP/2.0"), 505),
            "phương thức lạ": (request("PATCH", "/v1/health"), 501),
            "quá nhiều tiêu đề": (request("GET", "/v1/health", [f"X-{i}: 1" for i in range(200)]), 431),
            "phần đầu quá lớn": (request("GET", "/v1/health", ["X-A: " + "a" * 70000]), 431),
        }
        for name, (payload, status) in cases.items():
            with self.subTest(name):
                self.assertEqual(statuses(self.talk(payload + follow)), [status])

    def test_keep_alive_pipelining_and_http10(self):
        one = request("GET", "/v1/health", key=None)
        self.assertEqual(statuses(self.talk(one * 3)), [200, 200, 200])
        last = request("GET", "/v1/health", ["Connection: close"], key=None)
        self.assertEqual(statuses(self.talk(last + one)), [200])
        old = request("GET", "/v1/health", version="HTTP/1.0", key=None)
        data = self.talk(old + old, half_close=False)          # HTTP/1.0: máy chủ tự đóng sau câu đầu
        self.assertEqual(statuses(data), [200])

    def test_refusals_close_so_the_body_is_never_read_as_a_request(self):
        hidden = request("GET", "/v1/collections")
        wrong = request("POST", "/v1/collections", body=hidden, key="sai")
        self.assertEqual(statuses(self.talk(wrong)), [401])
        big = request("POST", "/v1/collections", ["Content-Length: %d" % (2 << 20)]) + hidden
        self.assertEqual(statuses(self.talk(big)), [413])

    def test_expect_100_continue_only_after_the_key_and_size_pass(self):
        body = json.dumps(dict(name="exp", dim=4)).encode()
        for key, length, want in (("sai", len(body), 401), ("a_admin", 2 << 20, 413)):
            with self.subTest(want), self.server.connect() as sock:
                sock.sendall(request("POST", "/v1/collections",
                                     [f"Content-Length: {length}", "Expect: 100-continue"], key=key))
                self.assertEqual(statuses(read_response(sock)), [want])      # không có 100: thân không bao giờ gửi
        with self.server.connect() as sock:
            sock.sendall(request("POST", "/v1/collections",
                                 [f"Content-Length: {len(body)}", "Expect: 100-continue", "Connection: close"]))
            self.assertEqual(sock.recv(100), b"HTTP/1.1 100 Continue\r\n\r\n")
            sock.sendall(body)
            self.assertEqual(statuses(read_all(sock)), [201])

    def test_truncated_body_and_hang_up_leave_the_server_working(self):
        half = request("POST", "/v1/collections", ["Content-Length: 100"]) + b'{"name":'
        self.assertEqual(statuses(self.talk(half)), [400])    # bên gửi chỉ đóng chiều gửi: vẫn đọc được mã lỗi
        self.talk(b"GET /v1/hea")
        with Client(self.server.url, "a_admin") as c:
            self.assertTrue(c.health()["ok"])
            self.assertNotIn("name", c.list())

    def test_error_text_with_half_a_surrogate_pair_is_still_json(self):
        data = self.talk(request("POST", "/v1/collections", body=b'{"name":"\\ud800","dim":4}'))
        self.assertEqual(statuses(data), [400])
        self.assertIn("error", json.loads(data.partition(b"\r\n\r\n")[2]))

    def test_small_requests_are_not_held_back_by_the_network_stack(self):
        """Đầu và thân trả lời ghi một lần; hai lần ghi làm Linux giữ gói thứ hai ~40 ms (Nagle)."""
        with Client(self.server.url, "a_read") as c:
            c.health()
            times = []
            for _ in range(20):
                began = time.perf_counter()
                c.list()
                times.append(time.perf_counter() - began)
        self.assertLess(sorted(times)[len(times) // 2], 0.02)


class TestSlowClients(Running):
    EXTRA = dict(socket_timeout_s=1, body_timeout_s=2, max_connections=3)

    def trickle(self, sock, byte, every=0.3, limit=15):
        """Nhỏ giọt từng byte (không lúc nào im quá socket_timeout_s) cho tới khi máy chủ đóng; trả thời gian."""
        began = time.monotonic()
        sock.settimeout(every)
        data = b""
        while time.monotonic() - began < limit:
            try:
                sock.sendall(byte)
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
            except socket.timeout:
                continue
            except ConnectionError:
                break
        return time.monotonic() - began, data

    def test_a_head_sent_one_byte_at_a_time_is_cut_off(self):
        with self.server.connect() as sock:
            sock.sendall(b"GET /v1/health HTTP/1.1\r\nX: ")
            seconds, data = self.trickle(sock, b"a")
        self.assertLess(seconds, 8)
        self.assertIn(statuses(data), ([], [408]))

    def test_a_body_sent_one_byte_at_a_time_is_cut_off(self):
        with self.server.connect() as sock:
            sock.sendall(request("POST", "/v1/collections", ["Content-Length: 1000"]))
            seconds, data = self.trickle(sock, b" ")
        self.assertLess(seconds, 8)
        self.assertIn(statuses(data), ([], [408]))

    def test_silent_half_body_gets_408(self):
        with self.server.connect() as sock:
            sock.sendall(request("POST", "/v1/collections", ["Content-Length: 1000"]) + b"{")
            self.assertEqual(statuses(read_all(sock)), [408])

    def test_connections_past_the_limit_get_503_and_slots_come_back(self):
        time.sleep(0.2)                                       # để các kết nối của bài trước trả chỗ
        held = [self.server.connect() for _ in range(3)]
        try:
            for sock in held:
                sock.sendall(b"GET ")                         # giữ chỗ
            time.sleep(0.2)
            with self.server.connect() as sock:
                self.assertEqual(statuses(read_all(sock)), [503])
        finally:
            for sock in held:
                sock.close()
        deadline = time.monotonic() + 10
        while True:
            try:
                with Client(self.server.url, "a_read") as c:
                    c.list()
                break
            except (SynVecError, ConnectionError):
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.1)


def self_signed(directory):
    """(chứng chỉ, khoá) tự ký cho 127.0.0.1, tạo bằng lệnh openssl."""
    openssl = shutil.which("openssl")
    if openssl is None:
        raise unittest.SkipTest("không có lệnh openssl để tạo chứng chỉ thử")
    cert, key = directory / "cert.pem", directory / "key.pem"
    subprocess.run([openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", "/CN=127.0.0.1",
                    "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", str(key), "-out", str(cert)],
                   check=True, capture_output=True, timeout=60)
    return cert, key


class TestTls(Running):
    @classmethod
    def config(cls):
        cls.cert, cls.key = self_signed(cls.tmp)
        return dict(super().config(), tls_cert=str(cls.cert), tls_key=str(cls.key), socket_timeout_s=30)

    def setUp(self):
        trust = mock.patch.dict(os.environ, SSL_CERT_FILE=str(self.cert))
        trust.start()
        self.addCleanup(trust.stop)

    def test_https_works_and_plain_http_is_not_answered(self):
        self.assertTrue(self.server.url.startswith("https://"))
        with Client(self.server.url, "a_admin") as c:
            c.create("t", 4, scale=1.0)
            c.upsert("t", [1, 2], np.eye(4)[:2])
            self.assertEqual(c.search("t", [0, 1, 0, 0], 1)[0]["id"], 2)
        self.assertEqual(statuses(self.talk(request("GET", "/v1/health"), half_close=False)), [])
        self.assertGreaterEqual(self.server.httpd.handshake_failures, 1)

    def test_untrusted_certificate_is_rejected_by_the_client(self):
        with mock.patch.dict(os.environ):
            del os.environ["SSL_CERT_FILE"]
            with Client(self.server.url, "a_read") as c, self.assertRaises(ssl.SSLError):
                c.list()

    def test_a_client_that_never_finishes_the_handshake_blocks_nobody(self):
        with self.server.connect():                           # im lặng, chưa gửi ClientHello
            began = time.monotonic()
            with Client(self.server.url, "a_read", timeout=10) as c:
                c.list()
            self.assertLess(time.monotonic() - began, 5)

    def test_old_protocol_versions_are_refused(self):
        context = ssl.create_default_context(cafile=str(self.cert))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            context.minimum_version = context.maximum_version = ssl.TLSVersion.TLSv1_1
        with self.server.connect() as sock, self.assertRaises((ssl.SSLError, ConnectionError)):
            context.wrap_socket(sock, server_hostname="127.0.0.1")

    def test_replica_follows_over_https(self):
        with Client(self.server.url, "a_admin") as c:
            c.create("copy", 4, scale=1.0)
            c.upsert("copy", [7], np.eye(4)[:1])
        follower = Server(dict(root=str(self.tmp / "follower"), host="127.0.0.1", port=0, gpu=None,
                               snapshot_every_s=0, tenants=tenants(KEYS),
                               follow=[dict(leader=self.server.url, key="a_repl", tenant="a", collections=["copy"],
                                            interval_s=0.05)]))
        try:
            with Client(follower.url, "a_read") as c:
                deadline = time.monotonic() + 30
                while "copy" not in c.list() or c.info("copy")["rows"] < 1:
                    self.assertLess(time.monotonic(), deadline, "bản sao không bắt kịp qua https")
                    time.sleep(0.05)
        finally:
            follower.stop()

    def test_bad_tls_settings_stop_the_server_before_it_opens_data(self):
        for extra, error in ((dict(tls_key=str(self.key)), ValueError),
                             (dict(tls_cert=str(self.tmp / "khong-co.pem")), OSError),
                             (dict(tls_cert=str(self.key), tls_key=str(self.cert)), ssl.SSLError)):
            root = self.tmp / "never"
            with self.subTest(sorted(extra)), self.assertRaises(error):
                serve(dict(root=str(root), port=0, gpu=None, **extra))
            self.assertFalse(root.exists())


class TestMetrics(Running):
    OPS = "ops-key"

    @classmethod
    def config(cls):
        return dict(super().config(), metrics_keys=[hash_key(cls.OPS)])

    def fetch(self, key):
        req = urllib.request.Request(self.server.url + "/metrics", headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=20) as r:
            self.assertEqual(r.headers["Content-Type"], "text/plain; version=0.0.4; charset=utf-8")
            return r.read().decode()

    def samples(self, text):
        out = {}
        for line in text.splitlines():
            if not line.startswith("#"):
                name, value = line.rsplit(" ", 1)
                out[name] = float(value)
        return out

    def test_each_tenant_sees_only_itself_and_the_operator_sees_all(self):
        with Client(self.server.url, "a_admin") as a, Client(self.server.url, "b_admin") as b:
            a.create("alpha", 4, scale=1.0)
            b.create("bravo", 4, scale=1.0)
            a.upsert("alpha", [1, 2], np.eye(4)[:2])
            a.search("alpha", [1, 0, 0, 0], 1)
            a.search("alpha", [1, 0, 0, 0], 1)
            with self.assertRaises(SynVecError):
                a.call("GET", "/v1/collections/alpha/nhan-bia-dat")
        seen_a, seen_b, seen_ops = self.fetch("a_read"), self.fetch("b_admin"), self.fetch(self.OPS)
        self.assertIn('synvec_collection_rows{tenant="a",collection="alpha"} 2', seen_a)
        self.assertNotIn("bravo", seen_a)
        self.assertNotIn('tenant="b"', seen_a)
        self.assertNotIn("alpha", seen_b)
        self.assertNotIn('tenant="a"', seen_b)
        for name in ("alpha", "bravo"):
            self.assertIn(name, seen_ops)
        self.assertNotIn("nhan-bia-dat", seen_ops)
        got = self.samples(seen_a)
        count = 'synvec_request_duration_seconds_count{tenant="a",action="search",status="200"}'
        self.assertEqual(got[count], 2)
        self.assertEqual(got[count.replace("_count", "_bucket").replace('"200"}', '"200",le="+Inf"}')], 2)
        buckets = [v for n, v in got.items() if n.startswith("synvec_request_duration_seconds_bucket")
                   and 'action="search"' in n]
        self.assertEqual(buckets, sorted(buckets))             # bậc cộng dồn
        self.assertEqual(got['synvec_collection_searches_total{tenant="a",collection="alpha"}'], 2)
        self.assertIn("synvec_gpu_used_bytes 0", seen_a)
        self.assertNotIn("turned_away", seen_a)                # số của cả máy: chỉ người vận hành
        self.assertIn("synvec_connections_turned_away_total 0", seen_ops)

    def test_metrics_needs_a_key_and_the_operator_key_opens_nothing_else(self):
        self.assertEqual(statuses(self.talk(request("GET", "/metrics", key=None))), [401])
        self.assertEqual(statuses(self.talk(request("GET", "/metrics", key="sai"))), [401])
        self.assertEqual(statuses(self.talk(request("GET", "/v1/collections", key=self.OPS))), [401])
        self.assertEqual(statuses(self.talk(request("POST", "/metrics", key=self.OPS))), [405])
        self.assertIn('status="401"', self.fetch(self.OPS))

    def test_scraping_while_collections_come_and_go(self):
        stop, failed = threading.Event(), []

        def churn():
            with Client(self.server.url, "a_admin") as c:
                while not stop.is_set():
                    try:
                        c.create("tam", 4)
                        c.drop("tam")
                    except Exception as e:
                        failed.append(e)
                        return

        worker = threading.Thread(target=churn)
        worker.start()
        try:
            for _ in range(100):
                self.fetch(self.OPS)
        finally:
            stop.set()
            worker.join()
        self.assertEqual(failed, [])

    def test_bad_metrics_and_limit_settings_are_rejected(self):
        for extra in (dict(metrics_keys=["ngắn"]), dict(metrics_keys=[hash_key("a_read")]),
                      dict(metrics_keys=[hash_key("x"), hash_key("x")]), dict(max_connections=0),
                      dict(max_connections=1.5), dict(body_timeout_s=-1), dict(socket_timeout_s="60")):
            with self.subTest(extra), self.assertRaises(ValueError):
                check_config(dict(self.config(), **extra))

if __name__ == "__main__":
    unittest.main()
