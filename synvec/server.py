"""Cổng mạng HTTP/JSON của SynVec, có khoá theo dự án và phân quyền.

Tệp cấu hình (JSON), ví dụ:
{
  "root": "D:/synvec-data", "host": "127.0.0.1", "port": 7700,
  "gpu": 0, "gpu_budget_mb": 6000, "segment_rows": 1048576,
  "snapshot_every_s": 60, "compact_ratio": 0.3, "keep_warm_ms": 0, "max_body_mb": 256, "socket_timeout_s": 60,
  "backup_dir": "D:/synvec-backup", "max_batch": 8,
  "models": {"embed": {...}, "rerank": {...}},
  "tenants": {"demo": {"keys": {"<sha256 của khoá>": "admin"}}},
  "follow": [{"leader": "http://may-chu:7700", "key": "<khoá replicate của máy chủ>", "tenant": "demo",
              "collections": ["kb"], "interval_s": 1.0}]
}
Mỗi khoá thuộc đúng một dự án; dự án chỉ thấy bộ sưu tập của mình. Quyền:
  read      tìm, xem danh sách/thông tin
  write     read + ghi, xoá
  admin     write + tạo/xoá bộ sưu tập, ảnh chụp, dọn, sao lưu
  replicate read + đọc dòng thay đổi (cho máy bản sao)
gpu: số thứ tự card NVIDIA, null = chạy CPU, "auto" = card số 0 nếu máy có, không thì CPU.
max_batch (1-16, mặc định 8): số câu hỏi đến cùng lúc được gộp vào một lượt quét. 16 lợi khi gửi nhiều câu một lần
hoặc có từ vài chục người hỏi cùng lúc trên card.
models (tuỳ chọn, cần torch + transformers; xem models.py): tạo vector và xếp hạng lại ngay trên máy chủ. Khi có:
  tạo bộ sưu tập không cần "dim"; upsert nhận "texts" không kèm vector; search nhận "text"/"texts", "rerank",
  "candidates". Không có mô hình vẫn lưu văn bản kèm vector và trả lại được bằng "with_text".
Tìm từ khoá (không cần mô hình): POST .../keywords {"query": "...", "k", "filter", "mode": "any"|"all", "with_text"};
  gửi thêm một vector ("vector"/"vector_b64") thì thành tìm lai (trộn thứ hạng vector + từ khoá, "vector_weight",
  "keyword_weight"); có mô hình thì "hybrid": true tự tạo vector từ chính "query".
Tìm gần đúng (mặc định tắt), gửi trong thân search/keywords: "coarse": N (xếp sơ bộ bằng chỉ mục 1 bit, chấm lại N
  hàng), "probe": P (chỉ quét P cụm; trước đó quản trị gọi POST .../cluster {"clusters": n}, bỏ trống thì tự chọn).
socket_timeout_s: kết nối im lặng quá số giây này bị đóng (đang gửi dở thân thì trả 408).
503 = bộ sưu tập không mở được hoặc chỉ mục đang chờ dựng lại (thử lại). Lỗi 500 khi ghi có thể là dữ liệu đã bền
nhưng chưa vào chỉ mục: gửi lại cùng id là an toàn.
Khoá chỉ lưu dạng băm SHA-256; tạo khoá: python -m synvec newkey --config cfg.json --tenant demo --role admin
Tạo tệp cấu hình đầu tiên kèm khoá quản trị: python -m synvec init --config cfg.json
"""
import base64
import hashlib
import hmac
import json
import socket
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import kernels as K
from .collection import BadRequest, Unavailable, is_int
from .database import Database, check_name
from .text import TextSearch

ROLES = {"read": {"read"}, "write": {"read", "write"}, "admin": {"read", "write", "admin"},
         "replicate": {"read", "replicate"}}
VERSION = "1"


def hash_key(key):
    return hashlib.sha256(key.encode()).hexdigest()


def auto_gpu():
    """Card số 0 nếu máy có card NVIDIA dùng được, không thì None (chạy CPU, cùng kết quả)."""
    from . import paths  # noqa: F401
    from synbit.cuda import CudaError, device_names
    try:
        return 0 if device_names() else None
    except (OSError, CudaError) as e:      # máy không có driver hoặc driver không thấy card
        K.log("không dùng được card, chạy CPU:", e)
        return None


def load_config(path):
    cfg = check_config(json.loads(Path(path).read_text(encoding="utf-8")))
    if cfg.get("gpu") == "auto":
        cfg["gpu"] = auto_gpu()
    return cfg


def check_config(cfg):
    seen = set()
    for tenant, spec in cfg.get("tenants", {}).items():
        check_name("dự án", tenant)
        for h, role in spec.get("keys", {}).items():
            if role not in ROLES:
                raise ValueError(f"quyền lạ {role} của dự án {tenant}")
            if h.lower() in seen:
                raise ValueError(f"một khoá được gán cho hơn một chỗ (dự án {tenant})")
            seen.add(h.lower())
    return cfg


def open_database(cfg):
    mb = cfg.get("gpu_budget_mb")
    return Database(cfg["root"], gpu=cfg.get("gpu", 0), gpu_budget_bytes=None if mb is None else int(mb) << 20,
                    segment_rows=cfg.get("segment_rows", 1 << 20), snapshot_every_s=cfg.get("snapshot_every_s", 60),
                    compact_ratio=cfg.get("compact_ratio", 0.3), keep_warm_ms=cfg.get("keep_warm_ms", 0),
                    **({"max_batch": cfg["max_batch"]} if "max_batch" in cfg else {}))


class HttpError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def vectors_from(body, dim):
    """'vector': [..] | 'vectors': [[..]] | 'vector_b64'/'vectors_b64': float32 little-endian; None nếu không gửi."""
    for key, many in (("vectors_b64", True), ("vector_b64", False)):
        if key in body:                      # chọn theo khoá có mặt: lô rỗng là chuỗi ""
            raw = base64.b64decode(body[key], validate=True)
            if len(raw) % (4 * dim):
                raise BadRequest(f"độ dài {key} không chia hết cho {dim} số float32")
            out = np.frombuffer(raw, "<f4").reshape(-1, dim)
            if not many and len(out) != 1:
                raise BadRequest(f"{key} phải chứa đúng một vector")
            return out
    if "vectors" in body:
        return np.asarray(body["vectors"], np.float32)
    if "vector" in body:
        return np.asarray(body["vector"], np.float32)[None]
    return None


def bool_flags(body, **defaults):
    """{tên: giá trị} của các cờ true/false trong thân yêu cầu (thiếu thì lấy mặc định); khác kiểu bool thì từ chối."""
    flags = {name: body.get(name, default) for name, default in defaults.items()}
    for name, value in flags.items():
        if not isinstance(value, bool):
            raise BadRequest(f"{name} phải là true hoặc false")
    return flags


def approximate(body):
    """Hai tuỳ chọn tìm gần đúng, người hỏi phải tự gửi (bộ sưu tập kiểm giá trị)."""
    return {name: body[name] for name in ("coarse", "probe") if name in body}


def encode_changes(rows):
    out = []
    for rid, seq, deleted, vec, cols, txt in rows:
        out.append(dict(id=rid, seq=seq, deleted=bool(deleted),
                        vec=None if deleted else base64.b64encode(vec).decode(),
                        cols=None if deleted else np.frombuffer(cols, "<i4").tolist(), text=txt))
    return out


def decode_changes(items):
    rows = []
    for it in items:
        vec = None if it["deleted"] else np.frombuffer(base64.b64decode(it["vec"]), "<f4")
        rows.append((int(it["id"]), int(it["seq"]), bool(it["deleted"]), vec,
                     None if it["deleted"] else np.asarray(it["cols"], np.int32), it.get("text")))
    return rows


class Api:
    """Phần xử lý không phụ thuộc HTTP: (phương thức, đường dẫn, quyền, thân) -> (mã, JSON)."""

    def __init__(self, cfg, db, text=None):
        self.cfg, self.db = cfg, db
        self.text = text or TextSearch()
        self.keys = {}
        for tenant, spec in cfg.get("tenants", {}).items():
            for h, role in spec.get("keys", {}).items():
                self.keys[h.lower()] = (tenant, role)
        self.backup_dir = Path(cfg["backup_dir"]) if cfg.get("backup_dir") else None

    def identify(self, path, header):
        """(dự án, quyền) của người gọi; None cho đường dẫn không cần khoá. Chỉ cần phần đầu yêu cầu."""
        if [p for p in path.split("/") if p] == ["v1", "health"]:
            return None
        return self.auth(header)

    def auth(self, header):
        if not header or not header.startswith("Bearer "):
            raise HttpError(401, "thiếu khoá (Authorization: Bearer ...)")
        h = hash_key(header[7:].strip())
        for known, who in self.keys.items():
            if hmac.compare_digest(known, h):
                return who
        raise HttpError(401, "khoá không hợp lệ")

    @staticmethod
    def need(role, right):
        if right not in ROLES[role]:
            raise HttpError(403, f"quyền {role} không được {right}")

    def handle(self, method, path, query, body, who):
        url = [p for p in path.split("/") if p]
        if who is None:
            if method != "GET":
                raise HttpError(405, "phương thức không hỗ trợ")
            return 200, dict(ok=True, version=VERSION, gpu=None if self.db.gpu is None else self.db.gpu.name,
                             gpu_used_bytes=self.db.gpu_used, gpu_budget_bytes=self.db.budget)
        tenant, role = who
        if url[:2] != ["v1", "collections"]:
            raise HttpError(404, "không có đường dẫn này")
        rest = url[2:]
        if not rest:
            if method == "GET":
                self.need(role, "read")
                return 200, dict(collections=self.db.list(tenant))
            if method == "POST":
                self.need(role, "admin")
                dim = body.get("dim")
                if dim is None and self.text.embedder is not None:
                    dim = self.text.embedder.dim
                col = self.db.create(tenant, body.get("name"), dim, body.get("columns", []),
                                     body.get("normalize", False), body.get("scale"), body.get("segment_rows"),
                                     partition_by=body.get("partition_by"))
                return 201, col.info()
            raise HttpError(405, "phương thức không hỗ trợ")
        try:
            col = self.db.get(tenant, rest[0])
        except KeyError as e:
            raise HttpError(404, str(e.args[0])) from None
        action = rest[1] if len(rest) > 1 else None
        if len(rest) > 2:
            raise HttpError(404, "không có đường dẫn này")
        if action is None and method == "GET":
            self.need(role, "read")
            return 200, col.info()
        if action is None and method == "DELETE":
            self.need(role, "admin")
            self.db.drop(tenant, rest[0])
            return 200, dict(dropped=rest[0])
        if method == "GET" and action == "changes":
            self.need(role, "replicate")
            since = int(query.get("since", ["0"])[0])
            if not 0 <= since < 2 ** 63:
                raise BadRequest("since phải là số nguyên không âm 64 bit")
            limit = max(1, min(int(query.get("limit", ["5000"])[0]), 50000))
            rows = col.changes(since, limit)
            return 200, dict(changes=encode_changes(rows), seq=col.store.seq, meta=dict(
                dim=col.dim, columns=col.columns, normalize=bool(col.meta.get("normalize")), scale=col.scale,
                segment_rows=col.seg_rows, lineage=col.meta.get("lineage"), embedder=col.meta.get("embedder"),
                partition_by=col.meta.get("partition_by")))
        if method != "POST":
            raise HttpError(405, "phương thức không hỗ trợ")
        if action == "search":
            self.need(role, "read")
            flags = bool_flags(body, refine=True, rerank=False, with_text=False)
            texts = body["texts"] if "texts" in body else [body["text"]] if "text" in body else None
            results = self.text.search(col, texts, body.get("k", 10), body.get("filter"),
                                       candidates=body.get("candidates"), vectors=vectors_from(body, col.dim),
                                       **flags, **approximate(body))
            if any(key in body for key in ("texts", "vectors", "vectors_b64")):
                return 200, dict(results=results)
            return 200, dict(hits=results[0])
        if action == "keywords":
            self.need(role, "read")
            flags = bool_flags(body, refine=True, with_text=False, hybrid=False)
            weights = {name: body[name] for name in ("vector_weight", "keyword_weight") if name in body}
            hits = self.text.keyword_search(col, body.get("query"), body.get("k", 10), body.get("filter"),
                                            mode=body.get("mode", "any"), vectors=vectors_from(body, col.dim),
                                            **flags, **weights, **approximate(body))
            return 200, dict(hits=hits)
        if action == "upsert":
            self.need(role, "write")
            if "rows" in body:
                rows = body["rows"]
                ids = [r["id"] for r in rows]
                vecs = (np.asarray([r["vector"] for r in rows], np.float32)
                        if any("vector" in r for r in rows) else None)
                cols = [r.get("columns") for r in rows]
                texts = [r.get("text") for r in rows] if any("text" in r for r in rows) else None
            else:
                texts = body.get("texts")
                ids = body.get("ids", [])
                vecs = vectors_from(body, col.dim)
                given = body.get("columns")
                if given is not None and not (isinstance(given, dict) and
                                              all(isinstance(v, list) and len(v) == len(ids) for v in given.values())):
                    raise BadRequest("columns phải là {tên cột: danh sách dài bằng ids}")
                cols = [{n: given[n][i] for n in given} for i in range(len(ids))] if given else None
            return 200, self.text.upsert(col, ids, texts, cols, vecs)
        if action == "delete":
            self.need(role, "write")
            return 200, col.delete(body.get("ids", []))
        if action == "snapshot":
            self.need(role, "admin")
            return 200, col.snapshot()
        if action == "compact":
            self.need(role, "admin")
            return 200, col.compact()
        if action == "cluster":
            self.need(role, "admin")
            return 200, col.build_clusters(body.get("clusters"), body.get("groups"))
        if action == "backup":
            self.need(role, "admin")
            if self.backup_dir is None:
                raise HttpError(400, "máy chủ chưa cấu hình backup_dir")
            label = check_name("bản sao lưu", body.get("label") or time.strftime("%Y%m%d-%H%M%S"))
            return 200, self.db.backup(tenant, rest[0], self.backup_dir / tenant / rest[0] / label)
        raise HttpError(404, "không có thao tác này")


def make_handler(api, max_body, socket_timeout):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = socket_timeout     # bên gọi im lặng quá lâu (kể cả giữa thân yêu cầu) thì đóng, không treo luồng

        def log_message(self, fmt, *args):      # không in mỗi yêu cầu ra stderr
            pass

        def _reply(self, status, obj):
            data = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def _refuse(self, error, unread):
            """Trả lỗi trước khi nhận thân, rồi đọc bỏ phần thân còn lại để bên gửi đọc được mã lỗi.

            Phải đọc bỏ hết: đóng khi còn dữ liệu chưa đọc thì bên gửi bị cắt giữa chừng (broken pipe), mất mã lỗi.
            Không giữ dữ liệu trong bộ nhớ; chỉ chặn theo tổng thời gian (socket_timeout)."""
            self.close_connection = True
            self._reply(error.status, dict(error=str(error)))
            deadline = time.monotonic() + socket_timeout
            try:
                while unread > 0 and time.monotonic() < deadline:
                    chunk = self.rfile.read1(min(unread, 1 << 20))
                    if not chunk:
                        break
                    unread -= len(chunk)
            except OSError:                  # bên gửi đóng ngay sau khi đọc mã lỗi, hoặc im lặng: thôi đọc bỏ
                pass

        def _do(self, method):
            try:
                length = self.headers.get("Content-Length") or "0"
                if not length.isdecimal():
                    return self._refuse(HttpError(400, "Content-Length sai"), 0)
                n = int(length)
                if "Transfer-Encoding" in self.headers:     # không đọc thân chia khúc: đóng kết nối
                    return self._refuse(HttpError(411, "cần Content-Length (không nhận thân chia khúc)"), 0)
                u = urlparse(self.path)
                try:
                    who = api.identify(u.path, self.headers.get("Authorization"))
                    if n > max_body:
                        raise HttpError(413, "thân yêu cầu quá lớn")
                except HttpError as e:
                    return self._refuse(e, n)
                try:
                    raw = self.rfile.read(n) if n else b""
                except TimeoutError:
                    return self._refuse(HttpError(408, "đọc thân yêu cầu quá thời gian"), 0)
                try:
                    body = json.loads(raw) if raw else {}
                except (json.JSONDecodeError, RecursionError):
                    raise HttpError(400, "thân không phải JSON") from None
                if not isinstance(body, dict):
                    raise HttpError(400, "thân phải là đối tượng JSON")
                status, obj = api.handle(method, u.path, parse_qs(u.query), body, who)
                self._reply(status, obj)
            except HttpError as e:
                self._reply(e.status, dict(error=str(e)))
            except (BadRequest, ValueError, TypeError, KeyError, OverflowError) as e:
                self._reply(400, dict(error=str(e)))
            except Unavailable as e:
                self._reply(503, dict(error=str(e)))
            except Exception as e:                       # lỗi máy chủ: trả 500 và ghi đủ dấu vết
                K.log("lỗi máy chủ", traceback.format_exc())
                self._reply(500, dict(error=f"lỗi máy chủ: {e!r}"))

        def do_GET(self):
            self._do("GET")

        def do_POST(self):
            self._do("POST")

        def do_DELETE(self):
            self._do("DELETE")

    return Handler


class Follower(threading.Thread):
    """Máy bản sao: hỏi máy chủ các thay đổi sau seq đã có, ghi bền rồi áp vào chỉ mục. Bản sao chỉ đọc."""

    def __init__(self, db, spec, stop):
        super().__init__(daemon=True, name=f"synvec-follow-{spec['tenant']}")
        from .client import Client
        self.db, self.spec, self.stop = db, spec, stop
        self.client = Client(spec["leader"], spec["key"])
        self.state = {}

    def sync_once(self):
        """Chép mọi bộ sưu tập; một bộ lỗi không chặn các bộ còn lại (lỗi đầu tiên được ném ra sau cùng)."""
        total, failed = 0, []
        for name in self.spec["collections"]:
            try:
                total += self._sync(name)
            except Exception as e:
                failed.append(e)
        if failed:
            raise failed[0]
        return total

    def _sync(self, name):
        tenant, total = self.spec["tenant"], 0
        try:
            col = self.db.get(tenant, name)
        except KeyError:
            col = None
        since = col.store.seq if col is not None else 0
        while True:
            page = self.client.changes(name, since, self.spec.get("page", 5000))
            m = page["meta"]
            if col is None:
                col = self.db.create(tenant, name, m["dim"], m["columns"], m["normalize"], m["scale"],
                                     m["segment_rows"], replica_of=f"{self.spec['leader']}/{name}",
                                     lineage=m["lineage"], partition_by=m.get("partition_by"))
            elif col.meta.get("lineage") != m["lineage"]:
                raise BadRequest(f"nguồn của {name} không còn là dữ liệu đã chép (bị tạo lại hoặc khôi phục); "
                                 "xoá bản sao để chép lại từ đầu")
            if col.meta.get("embedder") != m.get("embedder"):     # máy chủ ghi nhận mô hình ở lô văn bản đầu
                col.set_meta(embedder=m.get("embedder"))
            rows = decode_changes(page["changes"])
            total += col.apply_changes(rows, m["scale"])
            self.state[name] = dict(seq=col.store.seq, leader_seq=page["seq"], at=time.time())
            if not rows:
                return total
            since = rows[-1][1]

    def run(self):
        reported = None
        try:
            while not self.stop.is_set():
                try:
                    self.sync_once()
                    reported = None
                except Exception as e:          # ghi lại (mỗi lỗi một lần cho tới khi đổi), thử lại sau
                    if repr(e) != reported:
                        reported = repr(e)
                        K.log("bản sao", reported)
                self.stop.wait(self.spec.get("interval_s", 1.0))
        finally:
            self.client.close()


class HttpServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = socket.SOMAXCONN   # mặc định chỉ 5: nhiều agent nối cùng lúc sẽ bị từ chối hoặc chờ lâu


def serve(cfg, ready=None):
    check_config(cfg)
    text = None
    if "models" in cfg:     # nạp trước CSDL: hạn mức card của chỉ mục tính từ phần còn trống sau khi mô hình đã nạp
        from .models import load
        text = TextSearch(*load(cfg["models"], cfg.get("gpu", 0)))
    db = open_database(cfg)
    api = Api(cfg, db, text)
    httpd = HttpServer((cfg.get("host", "127.0.0.1"), int(cfg.get("port", 7700))),
                       make_handler(api, int(cfg.get("max_body_mb", 256)) << 20,
                                    float(cfg.get("socket_timeout_s", 60))))
    stop = threading.Event()
    followers = [Follower(db, spec, stop) for spec in cfg.get("follow", [])]
    for f in followers:
        f.start()
    if ready is not None:
        ready(httpd, db, followers)
    try:
        httpd.serve_forever()
    finally:
        stop.set()
        for f in followers:
            f.join()
        httpd.server_close()
        db.close()
