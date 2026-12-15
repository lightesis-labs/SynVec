"""Máy chủ MCP: hai đời giao thức, công cụ đọc/ghi, lỗi đầu vào, máy chủ SynVec không tới được, và chạy thật qua
`python -m synvec mcp`."""
import io
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from synvec.client import Client  # noqa: E402
from synvec.mcp_server import LEGACY, META, MODERN, McpServer  # noqa: E402
from test_server import KEYS, Server, tenants  # noqa: E402

ENVELOPE = {META + "protocolVersion": MODERN[0], META + "clientCapabilities": {}}


def line(method, request_id=1, **params):
    return json.dumps(dict(jsonrpc="2.0", id=request_id, method=method, params=params)).encode() + b"\n"


def modern(method, request_id=1, **params):
    return line(method, request_id, _meta=ENVELOPE, **params)


def call(name, request_id=1, **arguments):
    return modern("tools/call", request_id, name=name, arguments=arguments)


def messages(data):
    return [json.loads(part) for part in data.splitlines()]


class Mcp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="synvec_mcp_"))
        cls.server = Server(dict(root=str(cls.tmp / "data"), host="127.0.0.1", port=0, gpu=None, snapshot_every_s=0,
                                 tenants=tenants(KEYS)))
        with Client(cls.server.url, "a_admin") as c:
            c.create("kb", 4, ["nam"], scale=1.0)
            c.upsert("kb", [1, 2], np.eye(4)[:2], {"nam": [2020, 2024]}, texts=["mèo đen", "chó vàng"])

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()
        shutil.rmtree(cls.tmp)

    def exchange(self, *lines, key="a_read", allow_write=False, url=None):
        out = io.BytesIO()
        with Client(url or self.server.url, key, timeout=20) as client:
            McpServer(client, allow_write, out).run(lines)
        return messages(out.getvalue())

    def one(self, request, **options):
        replies = self.exchange(request, **options)
        self.assertEqual(len(replies), 1, replies)
        return replies[0]

    def data(self, request, **options):
        result = self.one(request, **options)["result"]
        self.assertFalse(result["isError"], result)
        self.assertEqual(json.loads(result["content"][0]["text"]), result["structuredContent"])
        return result["structuredContent"]

    def failure(self, request, **options):
        result = self.one(request, **options)["result"]
        self.assertTrue(result["isError"], result)
        return result["content"][0]["text"]

    def test_discover_and_tool_list_in_the_current_protocol(self):
        found = self.one(modern("server/discover"))["result"]
        self.assertEqual(found["supportedVersions"], list(MODERN))
        self.assertEqual((found["resultType"], found["capabilities"]), ("complete", {"tools": {}}))
        self.assertEqual(found["_meta"][META + "serverInfo"]["name"], "synvec")
        names = [t["name"] for t in self.one(modern("tools/list"))["result"]["tools"]]
        self.assertEqual(names, ["list_collections", "collection_info", "list_programs", "search", "keyword_search"])
        names = [t["name"] for t in self.one(modern("tools/list"), allow_write=True)["result"]["tools"]]
        self.assertEqual(names[-3:], ["upsert", "add_if_new", "delete"])

    def test_older_clients_open_with_initialize(self):
        hello, pong, tools = self.exchange(
            line("initialize", 1, protocolVersion=LEGACY[1], capabilities={}, clientInfo={"name": "x", "version": "1"}),
            json.dumps(dict(jsonrpc="2.0", method="notifications/initialized")).encode() + b"\n",
            line("ping", 2), line("tools/list", 3))
        self.assertEqual(hello["result"]["protocolVersion"], LEGACY[1])
        self.assertNotIn("resultType", hello["result"])
        self.assertEqual(pong, {"jsonrpc": "2.0", "id": 2, "result": {}})
        self.assertEqual(len(tools["result"]["tools"]), 5)
        other = self.one(line("initialize", protocolVersion="1999-01-01"))["result"]
        self.assertEqual(other["protocolVersion"], LEGACY[0])

    def test_protocol_errors(self):
        cases = {
            "thiếu _meta": (line("tools/list"), -32602),
            "thiếu clientCapabilities": (line("tools/list", _meta={META + "protocolVersion": MODERN[0]}), -32602),
            "phương thức lạ": (modern("resources/list"), -32601),
            "ping ở đời mới": (modern("ping"), -32601),
            "công cụ lạ": (call("drop_everything"), -32602),
            "công cụ ghi đang tắt": (call("upsert", collection="kb", ids=[9]), -32602),
            "không phải JSON": (b"{oops\n", -32700),
            "không phải đối tượng": (b"[1]\n", -32600),
            "id lạ": (json.dumps(dict(jsonrpc="2.0", id=[1], method="tools/list")).encode() + b"\n", -32600),
        }
        for name, (request, code) in cases.items():
            with self.subTest(name):
                self.assertEqual(self.one(request)["error"]["code"], code)
        bad = self.one(line("tools/list", _meta=dict(ENVELOPE, **{META + "protocolVersion": "2030-01-01"})))["error"]
        self.assertEqual((bad["code"], bad["data"]), (-32022, {"supported": list(MODERN), "requested": "2030-01-01"}))
        self.assertEqual(self.exchange(b"\n", b'{"jsonrpc":"2.0","method":"notifications/x"}\n',
                                       b'{"jsonrpc":"2.0","id":5,"result":{}}\n'), [])

    def test_read_tools(self):
        self.assertIn("kb", self.data(call("list_collections"))["collections"])
        self.assertEqual(self.data(call("collection_info", collection="kb"))["columns"], ["nam"])
        hits = self.data(call("search", collection="kb", vector=[0, 1, 0, 0], k=1))["hits"]
        self.assertEqual((hits[0]["id"], hits[0]["text"]), (2, "chó vàng"))
        hits = self.data(call("search", collection="kb", vector=[0, 1, 0, 0], filter={"nam": [2000, 2021]},
                              with_text=False))["hits"]
        self.assertEqual([h["id"] for h in hits], [1])
        self.assertNotIn("text", hits[0])
        self.assertEqual(self.data(call("keyword_search", collection="kb", query="mèo"))["hits"][0]["id"], 1)

    def test_write_tools_need_the_flag_and_a_key_that_may_write(self):
        request = call("upsert", collection="kb", ids=[50], vectors=[[0, 0, 1, 0]], texts=["cá"])
        self.assertIn("403", self.failure(request, allow_write=True))
        self.assertEqual(self.data(request, key="a_write", allow_write=True)["written"], 1)
        removed = self.data(call("delete", collection="kb", ids=[50]), key="a_write", allow_write=True)
        self.assertEqual(removed["deleted"], 1)

    def test_bad_arguments_are_tool_errors_that_name_the_problem(self):
        for request, expected in (
                (call("search"), "collection is required"),
                (call("search", collection="kb", k=0), "at least 1"),
                (call("search", collection="kb", k=True), "type integer"),
                (call("search", collection="kb", vector=["a"]), "vector[0]"),
                (call("search", collection="kb", colection="kb"), "not a known argument"),
                (call("keyword_search", collection="kb", query="x", mode="some"), "one of"),
                (call("search", collection="khong-co", vector=[1, 0, 0, 0]), "404"),
                (call("search", collection="kb", vector=[1, 0]), "400"),
                (modern("tools/call", name="search", arguments=[1]), "type object")):
            with self.subTest(expected):
                self.assertIn(expected, self.failure(request))
        ragged = call("upsert", collection="kb", ids=[1, 2], vectors=[[1], [1, 2]])
        self.assertIn("invalid arguments", self.failure(ragged, key="a_write", allow_write=True))

    def test_unreachable_server_is_reported_not_crashed(self):
        text = self.failure(call("list_collections"), url="http://127.0.0.1:1")
        self.assertIn("cannot reach SynVec", text)

    def test_many_calls_at_once_each_get_their_own_answer(self):
        replies = self.exchange(*(call("search", i, collection="kb", vector=[1, 0, 0, 0], k=1) for i in range(40)))
        self.assertEqual(sorted(r["id"] for r in replies), list(range(40)))
        self.assertFalse(any(r["result"]["isError"] for r in replies))

    def test_a_cancelled_call_gets_no_reply(self):
        entered, release = threading.Event(), threading.Event()

        class Slow:
            url = "http://x"

            def list(self):
                entered.set()
                release.wait(20)
                return []

        out = io.BytesIO()
        server = McpServer(Slow(), False, out)
        cancel = dict(jsonrpc="2.0", method="notifications/cancelled", params=dict(requestId=7))
        with ThreadPoolExecutor(1) as pool:
            server.receive(call("list_collections", 7), pool)
            self.assertTrue(entered.wait(20))
            server.receive(json.dumps(cancel).encode(), pool)
            server.receive(modern("tools/list", 8), pool)
            release.set()
        self.assertEqual([m["id"] for m in messages(out.getvalue())], [8])

    def test_command_line_speaks_only_mcp_on_stdout_and_exits_at_end_of_input(self):
        env = dict(os.environ, SYNVEC_URL=self.server.url, SYNVEC_KEY="a_read", PYTHONIOENCODING="cp1252")
        process = subprocess.Popen([sys.executable, "-m", "synvec", "mcp"], cwd=HERE.parent, env=env,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        lines = queue.Queue()
        threading.Thread(target=lambda: [lines.put(x) for x in process.stdout], daemon=True).start()
        try:
            process.stdin.write(call("search", collection="kb", vector=[1, 0, 0, 0], k=1))
            process.stdin.flush()                             # trả lời ngay, không đợi hết đầu vào
            reply = json.loads(lines.get(timeout=90))
            self.assertEqual(reply["result"]["structuredContent"]["hits"][0]["text"], "mèo đen")
            process.stdin.close()
            self.assertEqual(process.wait(timeout=30), 0, process.stderr.read())
            self.assertTrue(lines.empty())
        finally:
            process.kill()
            process.wait()
            process.stdout.close()
            process.stderr.close()

    def test_command_line_refuses_to_start_without_address_and_key(self):
        env = {k: v for k, v in os.environ.items() if k not in ("SYNVEC_URL", "SYNVEC_KEY")}
        done = subprocess.run([sys.executable, "-m", "synvec", "mcp"], cwd=HERE.parent, env=env,
                              capture_output=True, input=b"", timeout=90)
        self.assertEqual(done.returncode, 2)
        self.assertEqual(done.stdout, b"")


if __name__ == "__main__":
    unittest.main()
