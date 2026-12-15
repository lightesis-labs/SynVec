"""Tính năng của lõi đi qua mạng: cột chữ / cột nhãn, hết hạn, tuỳ chọn khi hỏi, ghi-nếu-chưa-có, chương trình điểm,
bản sao và MCP. Kết quả qua máy chủ phải đúng như gọi thư viện trực tiếp."""
import io
import json
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from synvec.client import Client, SynVecError  # noqa: E402
from synvec.collection import Collection  # noqa: E402
from synvec.database import Database  # noqa: E402
from synvec.mcp_server import McpServer  # noqa: E402
from synvec.server import Follower, action_of, open_database  # noqa: E402
from test_mcp import call, messages  # noqa: E402
from test_server import Running  # noqa: E402

COLUMNS = ["nam", {"name": "nguoi", "type": "text"}, {"name": "the", "type": "tags", "max": 3}]
PROGRAM = "def diem(sim: f32, nam: i32, w: f32) -> f32:\n    return sim + w * f32(nam - 2000)\n"
VECTORS = np.array([[1, 0, 0, 0], [0.9, 0.1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], np.float32)
FILL = {"nam": np.array([2001, 2010, 2020, 2005]), "nguoi": ["an", "an", "bình", None],
        "the": [["x"], ["x", "y"], [], ["y"]]}


def fill(client, name, **create):
    client.create(name, 4, COLUMNS, scale=1.0, **create)
    client.upsert(name, np.arange(1, 5), VECTORS, FILL, texts=["mèo đen", "mèo vàng", "chó mực", "cá kho"])


def later(seconds):
    """Đồng hồ của mọi bộ sưu tập chạy trước `seconds` giây."""
    return mock.patch.object(Collection, "_now", lambda self: time.time() + seconds)


class Features(Running):
    def setUp(self):
        self.admin = self.client("a_admin")

    def client(self, key):
        client = Client(self.server.url, key)
        self.addCleanup(client.close)
        return client

    def refused(self, status, function, *args, **kwargs):
        with self.assertRaises(SynVecError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.status, status, caught.exception)

    def test_columns_filters_and_search_options_match_the_library(self):
        fill(self.admin, "kb")
        col = self.server.db.get("a", "kb")
        self.assertEqual(self.admin.info("kb")["columns"], COLUMNS)
        q = VECTORS[0]
        for filter_ in ({"nguoi": "an"}, {"the": "y"}, {"$or": [{"nguoi": "bình"}, {"nam": [2005, 2006]}]},
                        {"$not": {"the": {"any": ["x"]}}}, {"nam": {"in": np.array([2001, 2005])}}):
            with self.subTest(filter=str(filter_)):
                got = self.admin.search("kb", q, 4, filter_)
                direct = {k: ({n: v.tolist() for n, v in c.items()} if isinstance(c, dict) else c)
                          for k, c in filter_.items()} if "nam" in filter_ else filter_
                self.assertEqual(got, col.search(q, 4, direct))
        options = dict(min_score=np.float32(0.5), group_by="nguoi", diversity=0.25, exclude_ids={np.int64(1)})
        got = self.admin.search("kb", q, 4, **options)
        self.assertEqual(got, col.search(q, 4, min_score=0.5, group_by="nguoi", diversity=0.25, exclude_ids=[1]))
        self.assertEqual([h["id"] for h in got], [2])
        self.assertEqual(self.admin.search_many("kb", VECTORS[:2], 2, exclude_ids=[1]),
                         col.search_many(VECTORS[:2], 2, exclude_ids=[1]))

    def test_keyword_search_excludes_ids_and_refuses_vector_only_options(self):
        fill(self.admin, "tu")
        self.assertEqual({h["id"] for h in self.admin.keyword_search("tu", "mèo")}, {1, 2})
        self.assertEqual([h["id"] for h in self.admin.keyword_search("tu", "mèo", exclude_ids={1})], [2])
        mixed = self.admin.keyword_search("tu", "mèo", vector=VECTORS[0], exclude_ids=[1])
        self.assertNotIn(1, [h["id"] for h in mixed])
        for name, value in (("min_score", 1), ("group_by", "nam"), ("diversity", 0.5), ("program", "p")):
            with self.subTest(name):
                self.refused(400, self.admin.keyword_search, "tu", "mèo", **{name: value})

    def test_programs_are_managed_by_admins_and_used_by_readers(self):
        fill(self.admin, "prog")
        reader, writer = self.client("a_read"), self.client("a_write")
        self.refused(403, writer.set_program, "prog", "moi", PROGRAM)
        self.refused(403, reader.drop_program, "prog", "moi")
        self.assertEqual(self.admin.set_program("prog", "moi", PROGRAM), dict(name="moi", args={"w": "f32"}))
        self.assertEqual(reader.programs("prog"), {"moi": dict(source=PROGRAM, args={"w": "f32"})})
        self.assertEqual(reader.info("prog")["programs"], ["moi"])
        got = reader.search("prog", VECTORS[0], 4, program="moi", args={"w": np.float32(1.0)})
        self.assertEqual(got, self.server.db.get("a", "prog").search(VECTORS[0], 4, program="moi", args={"w": 1.0}))
        self.assertEqual(got[0]["id"], 3)
        self.refused(400, self.admin.set_program, "prog", "hong", "def")
        self.refused(400, reader.search, "prog", VECTORS[0], program="khong-co")
        self.refused(404, self.client("b_admin").programs, "prog")
        self.assertEqual(self.admin.drop_program("prog", "moi"), dict(dropped="moi"))
        self.refused(404, self.admin.drop_program, "prog", "moi")
        self.assertEqual(reader.programs("prog"), {})

    def test_rows_expire_and_ttl_is_checked(self):
        self.admin.create("han", 4, ["nam"], scale=1.0, ttl=True)
        self.admin.upsert("han", [1, 2, 3], VECTORS[:3], ttl_s=np.array([60.0, 7200.0, 7200.0]))
        rows = [dict(id=4, vector=VECTORS[3].tolist(), ttl_s=60), dict(id=5, vector=VECTORS[3].tolist())]
        self.admin.call("POST", "/v1/collections/han/upsert", dict(rows=rows))
        self.refused(400, self.admin.call, "POST", "/v1/collections/han/upsert", dict(rows=rows, ttl_s=5))
        self.refused(400, self.admin.upsert, "han", [9], VECTORS[:1], ttl_s=-1)
        with later(3600):
            hits = self.admin.search("han", VECTORS[0], 10)
        self.assertEqual(sorted(h["id"] for h in hits), [2, 3, 5])
        self.assertIn("expires_at", hits[0])
        self.admin.create("khong-han", 4, scale=1.0)
        self.refused(400, self.admin.upsert, "khong-han", [1], VECTORS[:1], ttl_s=5)

    def test_add_if_new(self):
        fill(self.admin, "nho")
        reader = self.client("a_read")
        args = ("nho", [1, 10, 11], np.array([VECTORS[3], VECTORS[0], [0, 0, 0, 1]], np.float32))
        self.refused(403, reader.add_if_new, *args, min_score=0.9)
        self.refused(400, self.admin.add_if_new, *args)
        self.refused(400, self.admin.add_if_new, "nho", [7, 7], VECTORS[:2], 0.9)
        out = self.admin.add_if_new(*args, min_score=0.9, columns={"nam": [1, 2, 3], "nguoi": ["an", "an", "an"]})
        self.assertEqual((out["added"], out["duplicates"], out["truncated"]), ([11], {1: 1, 10: 1}, 0))
        # cùng vector với hàng 1 nhưng của người khác: không tính là trùng
        out = self.admin.add_if_new("nho", [12], VECTORS[:1], 0.9, {"nguoi": ["cường"]}, same=["nguoi"])
        self.assertEqual(out["added"], [12])
        out = self.admin.add_if_new("nho", [13], VECTORS[:1], 0.9, filter={"nguoi": "không có"})
        self.assertEqual(out["added"], [13])

    def test_metrics_name_every_new_action(self):
        for method, action in (("GET", "programs"), ("POST", "add_if_new"), ("POST", "set_program"),
                               ("POST", "drop_program")):
            self.assertEqual(action_of(method, f"/v1/collections/kb/{action}"), action)
        self.assertEqual(action_of("GET", "/v1/collections/kb/upsert"), "other")

    def test_replica_gets_labels_programs_and_expiry(self):
        fill(self.admin, "nguon", ttl=True, partition_by="nguoi")
        self.admin.set_program("nguon", "moi", PROGRAM)
        self.admin.upsert("nguon", [9], VECTORS[:1], {"nguoi": ["tạm"]}, ttl_s=60)
        db = Database(self.tmp / "ban-sao", gpu=None, snapshot_every_s=0)
        self.addCleanup(db.close)
        follower = Follower(db, dict(leader=self.server.url, key="a_repl", tenant="a", collections=["nguon"], page=2),
                            threading.Event())
        self.addCleanup(follower.client.close)
        follower.sync_once()
        leader, replica = self.server.db.get("a", "nguon"), db.get("a", "nguon")

        def same(**options):
            for flt in (None, {"nguoi": "tạm"}, {"the": "y"}):
                self.assertEqual(replica.search(VECTORS[0], 10, flt, **options),
                                 leader.search(VECTORS[0], 10, flt, **options), flt)

        same()
        same(program="moi", args={"w": 0.5})
        with later(3600):
            self.assertNotIn(9, [h["id"] for h in replica.search(VECTORS[0], 10)])
        self.admin.upsert("nguon", [20], VECTORS[2:3], {"nguoi": ["mới"], "the": [["lạ"]]})
        self.admin.drop_program("nguon", "moi")
        follower.sync_once()
        same()
        self.assertEqual(replica.search(VECTORS[2], 1, {"the": "lạ"})[0]["id"], 20)
        self.assertEqual(replica.programs(), {})

    def test_replica_of_a_leader_without_the_new_fields(self):
        row = dict(id=1, seq=1, deleted=False, cols=[7], text=None,
                   vec="AACAPwAAAAAAAAAAAAAAAA==")                              # float32 [1, 0, 0, 0]
        meta = dict(dim=4, columns=["nam"], normalize=False, scale=1.0, segment_rows=1024, lineage="cu",
                    embedder=None)
        pages = [dict(changes=[row], seq=1, meta=meta), dict(changes=[], seq=1, meta=meta)]
        db = Database(self.tmp / "cu", gpu=None, snapshot_every_s=0)
        self.addCleanup(db.close)
        follower = Follower(db, dict(leader=self.server.url, key="a_repl", tenant="a", collections=["x"]),
                            threading.Event())
        follower.client = mock.Mock(changes=mock.Mock(side_effect=pages))
        self.assertEqual(follower.sync_once(), 1)
        self.assertEqual(db.get("a", "x").search(VECTORS[0], 1)[0]["columns"], {"nam": 7})

    def test_mcp_tools_reach_the_new_features(self):
        fill(self.admin, "mcp", ttl=True)
        self.admin.set_program("mcp", "moi", PROGRAM)

        def data(request):
            out = io.BytesIO()
            McpServer(self.client("a_write"), True, out).run([request])
            result = messages(out.getvalue())[0]["result"]
            self.assertFalse(result["isError"], result)
            return result["structuredContent"]

        self.assertIn("moi", data(call("list_programs", collection="mcp"))["programs"])
        hits = data(call("search", collection="mcp", vector=VECTORS[0].tolist(), program="moi", args={"w": 1.0},
                         exclude_ids=[3], filter={"the": {"any": ["x", "y"]}}))["hits"]
        self.assertEqual([h["id"] for h in hits], [2, 4, 1])
        hits = data(call("search", collection="mcp", vector=VECTORS[0].tolist(), group_by="nguoi", min_score=0.5))
        self.assertEqual([h["id"] for h in hits["hits"]], [1])
        hits = data(call("keyword_search", collection="mcp", query="mèo", exclude_ids=[1]))["hits"]
        self.assertEqual([h["id"] for h in hits], [2])
        out = data(call("add_if_new", collection="mcp", ids=[30, 31], vectors=[[1, 0, 0, 0], [0, 0, 0, 1]],
                        min_score=0.9, ttl_s=60, columns={"nguoi": ["an", "an"]}))
        self.assertEqual((out["added"], out["duplicates"]), ([31], {"30": 1}))
        data(call("upsert", collection="mcp", ids=[40], vectors=[[0, 0, 0, 1]], ttl_s=60,
                  columns={"the": [["z"]]}))
        self.assertEqual(self.admin.search("mcp", [0, 0, 0, 1], 1, {"the": "z"})[0]["id"], 40)


class Settings(unittest.TestCase):
    def test_keep_warm_settings_reach_the_database_only_when_given(self):
        tmp = Path(tempfile.mkdtemp(prefix="synvec_cfg_"))
        self.addCleanup(shutil.rmtree, tmp)
        for extra, idle in (({}, 10.0), (dict(keep_warm_idle_s=3, keep_warm_ms=0), 3.0)):
            db = open_database(dict(extra, root=str(tmp / str(idle)), gpu=None, snapshot_every_s=0))
            try:
                self.assertEqual(db.keep_warm_idle_s, idle)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
