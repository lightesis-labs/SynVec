"""Cổng mạng HTTP/JSON của SynVec, có khoá theo dự án và phân quyền.

Tệp cấu hình (JSON), ví dụ:
{
  "root": "D:/synvec-data", "host": "127.0.0.1", "port": 7700,
  "gpu": 0, "gpu_budget_mb": 6000, "segment_rows": 1048576,
  "snapshot_every_s": 60, "compact_ratio": 0.3, "max_body_mb": 256, "socket_timeout_s": 60,
  "backup_dir": "D:/synvec-backup", "max_batch": 16,
  "models": {"embed": {...}, "rerank": {...}},
  "tenants": {"demo": {"keys": {"<sha256 của khoá>": "admin"}}},
  "follow": [{"leader": "http://may-chu:7700", "key": "<khoá replicate của máy chủ>", "tenant": "demo",
              "collections": ["kb"], "interval_s": 1.0}]
}
Mỗi khoá thuộc đúng một dự án; dự án chỉ thấy bộ sưu tập của mình. Quyền:
  read      tìm, xem danh sách/thông tin
  write     read + ghi, xoá
  admin     write + tạo/xoá bộ sưu tập và chương trình điểm, ảnh chụp, dọn, sao lưu
  replicate read + đọc dòng thay đổi (cho máy bản sao)
gpu: số thứ tự card NVIDIA, null = chạy CPU, "auto" = card số 0 nếu máy có, không thì CPU.
max_batch (1-32, mặc định 16): trần số câu hỏi đến cùng lúc được gộp vào một lượt quét. Cỡ lượt thật tự chọn theo
số câu đang chờ (ít người hỏi: nửa trần để hai lượt gối nhau; đông: cả trần).
models (tuỳ chọn, cần torch + transformers; xem models.py): tạo vector và xếp hạng lại ngay trên máy chủ. Khi có:
  tạo bộ sưu tập không cần "dim"; upsert nhận "texts" không kèm vector; search nhận "text"/"texts", "rerank",
  "candidates". Không có mô hình vẫn lưu văn bản kèm vector và trả lại được bằng "with_text".
Tìm từ khoá (không cần mô hình): POST .../keywords {"query": "...", "k", "filter", "mode": "any"|"all", "with_text"};
  gửi thêm một vector ("vector"/"vector_b64") thì thành tìm lai (trộn thứ hạng vector + từ khoá, "vector_weight",
  "keyword_weight"); có mô hình thì "hybrid": true tự tạo vector từ chính "query".
Cột, hết hạn (xem schema.py): tạo bộ với "columns": ["nam", {"name": "lang", "type": "text"}, {"name": "tags",
  "type": "tags", "max": 4}] và "ttl": true; upsert thêm "ttl_s" (một số giây cho cả lô, danh sách, hoặc đặt ở từng
  hàng của "rows").
POST .../add_if_new {"ids", "vectors" | "texts", "min_score", "filter", "same", "columns", "ttl_s"}: chỉ ghi hàng
  chưa có id đó và chưa có hàng giống; trả {"added", "duplicates": {"id gửi": id đã có}}.
search nhận thêm "min_score", "group_by", "diversity", "exclude_ids", "program", "args"; keywords nhận "exclude_ids".
Chương trình điểm: GET .../programs; POST .../set_program {"name", "source"}, .../drop_program {"name"} (quản trị).
keep_warm_ms (mặc định 5, 0 = tắt), keep_warm_idle_s (mặc định 10): giữ card không hạ xung nhịp sau mỗi câu hỏi.
result_cache (mặc định 4096, 0 = tắt): số kết quả tìm được mỗi bộ sưu tập nhớ lại cho câu hỏi y hệt khi dữ liệu chưa đổi.
Tìm gần đúng (mặc định tắt), gửi trong thân search/keywords: "coarse": N (xếp sơ bộ bằng chỉ mục 1 bit, chấm lại N
  hàng), "probe": P (chỉ quét P cụm; trước đó quản trị gọi POST .../cluster {"clusters": n}, bỏ trống thì tự chọn),
  "graph": L (đi đồ thị trên card với danh sách L hàng, 32..128; trước đó quản trị gọi POST .../graph {}, gỡ bằng
  {"drop": true}; đồ thị không lưu đĩa, mở lại máy chủ thì dựng lại, chưa dựng thì tự tìm chính xác).
full_speed (mặc định true): trên Windows, xin không bị bóp tốc độ khi chạy nền (bị bóp thì chậm hơn khoảng một nửa);
  đặt false nếu muốn tiết kiệm điện. Hệ khác không ảnh hưởng.
socket_timeout_s: kết nối im lặng quá số giây này bị đóng (đang gửi dở thân thì trả 408).
503 = bộ sưu tập không mở được hoặc chỉ mục đang chờ dựng lại (thử lại). Lỗi 500 khi ghi có thể là dữ liệu đã bền
nhưng chưa vào chỉ mục: gửi lại cùng id là an toàn.
HTTPS (tuỳ chọn): "tls_cert" (chứng chỉ PEM, gồm cả chuỗi) và "tls_key" (khoá riêng); có thì cổng chỉ nhận HTTPS
  (TLS 1.2 trở lên). Máy bản sao đặt "leader": "https://..."; chứng chỉ tự ký thì đặt biến môi trường SSL_CERT_FILE.
Số đo (Prometheus): GET /metrics kèm khoá. Khoá của dự án chỉ thấy số của dự án đó; "metrics_keys": [<sha256>] là
  khoá người vận hành, thấy mọi dự án (tạo: python -m synvec newkey --config cfg.json --role metrics).
body_timeout_s (mặc định 600): thân một yêu cầu phải gửi xong trong chừng này giây. Phần đầu: socket_timeout_s.
max_connections (mặc định 1024): số kết nối cùng lúc; kết nối thêm bị trả 503.
Khoá chỉ lưu dạng băm SHA-256; tạo khoá: python -m synvec newkey --config cfg.json --tenant demo --role admin
Tạo tệp cấu hình đầu tiên kèm khoá quản trị: python -m synvec init --config cfg.json
"""
import base64
import hashlib
import hmac
import json
import re
import threading
import time
import traceback
from pathlib import Path
from urllib.parse import parse_qs

import numpy as np

from . import kernels as K
from . import wire
from .collection import BadRequest, Unavailable, is_int
from .database import Database, check_name
from .fullspeed import full_speed
from .metrics import CONTENT_TYPE as METRICS_TYPE, Metrics
from .text import TextSearch
from .wire import HttpError

ROLES = {"read": {"read"}, "write": {"read", "write"}, "admin": {"read", "write", "admin"},
         "replicate": {"read", "replicate"}}
VERSION = "1"
OPERATOR = (None, "metrics")            # khoá trong metrics_keys: không thuộc dự án nào, chỉ đọc được /metrics
# Thao tác POST trên một bộ sưu tập. Thêm đường dẫn mới trong Api.handle thì thêm tên vào đây (nhãn của số đo).
POST_ACTIONS = ("search", "keywords", "upsert", "add_if_new", "delete", "set_program", "drop_program", "snapshot",
                "compact", "cluster", "graph", "backup")
# Thao tác GET trên một bộ sưu tập (ngoài thông tin chung).
GET_ACTIONS = ("changes", "programs")
# Tuỳ chọn của search chuyển thẳng cho bộ sưu tập (nó kiểm giá trị); người hỏi không gửi thì không bật.
SEARCH_ONLY = ("min_score", "group_by", "diversity", "program", "args")
SEARCH_OPTIONS = ("coarse", "probe", "graph", "exclude_ids", *SEARCH_ONLY)
# Khoá cấu hình chuyển thẳng cho Database; không ghi thì theo mặc định của nó.
DATABASE_OPTIONS = ("max_batch", "keep_warm_ms", "keep_warm_idle_s", "result_cache")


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
    for h in cfg.get("metrics_keys", []):
        if not isinstance(h, str) or not re.fullmatch("[0-9a-fA-F]{64}", h):
            raise ValueError("metrics_keys phải là danh sách khoá đã băm SHA-256")
        if h.lower() in seen:
            raise ValueError("một khoá được gán cho hơn một chỗ (metrics_keys)")
        seen.add(h.lower())
    for name, default in (("max_connections", 1), ("body_timeout_s", 1), ("socket_timeout_s", 1)):
        value = cfg.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
            raise ValueError(f"{name} phải là số dương")
    if not is_int(cfg.get("max_connections", 1)):
        raise ValueError("max_connections phải là số nguyên")
    if not isinstance(cfg.get("full_speed", True), bool):
        raise ValueError("full_speed phải là true hoặc false")
    return cfg


def open_database(cfg):
    mb = cfg.get("gpu_budget_mb")
    return Database(cfg["root"], gpu=cfg.get("gpu", 0), gpu_budget_bytes=None if mb is None else int(mb) << 20,
                    segment_rows=cfg.get("segment_rows", 1 << 20), snapshot_every_s=cfg.get("snapshot_every_s", 60),
                    compact_ratio=cfg.get("compact_ratio", 0.3),
                    **{name: cfg[name] for name in DATABASE_OPTIONS if name in cfg})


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


def chosen(body, names):
    """{tên: giá trị} của các tuỳ chọn người hỏi có gửi (bộ sưu tập kiểm giá trị)."""
    return {name: body[name] for name in names if name in body}


def rows_from(body, dim):
    """Lô ghi: (ids, vectors, cột từng hàng, texts, ttl_s) từ "rows" hoặc từ "ids" + "vectors" + ...; phần không gửi
    là None."""
    ttl_s = body.get("ttl_s")
    if "rows" in body:
        rows = body["rows"]
        ids = [r["id"] for r in rows]
        vecs = (np.asarray([r["vector"] for r in rows], np.float32)
                if any("vector" in r for r in rows) else None)
        cols = [r.get("columns") for r in rows]
        texts = [r.get("text") for r in rows] if any("text" in r for r in rows) else None
        if any("ttl_s" in r for r in rows):
            if ttl_s is not None:
                raise BadRequest("ttl_s đặt cho cả lô hoặc ở từng hàng, không cả hai")
            ttl_s = [r.get("ttl_s") for r in rows]
        return ids, vecs, cols, texts, ttl_s
    ids = body.get("ids", [])
    given = body.get("columns")
    if given is not None and not (isinstance(given, dict) and
                                  all(isinstance(v, list) and len(v) == len(ids) for v in given.values())):
        raise BadRequest("columns phải là {tên cột: danh sách dài bằng ids}")
    cols = [{n: given[n][i] for n in given} for i in range(len(ids))] if given else None
    return ids, vectors_from(body, dim), cols, body.get("texts"), ttl_s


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


def action_of(method, path):
    """Tên thao tác cho số đo. Đường dẫn lạ gộp thành "other": bên gọi không đẻ ra được nhãn tuỳ ý."""
    url = [p for p in path.split("/") if p]
    if url == ["v1", "health"]:
        return "health"
    if url == ["metrics"]:
        return "metrics"
    if url[:2] == ["v1", "collections"]:
        if len(url) == 2:
            return {"GET": "list", "POST": "create"}.get(method, "other")
        if len(url) == 3:
            return {"GET": "info", "DELETE": "drop"}.get(method, "other")
        if len(url) == 4 and url[3] in {"GET": GET_ACTIONS, "POST": POST_ACTIONS}.get(method, ()):
            return url[3]
    return "other"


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
        self.metrics_keys = [h.lower() for h in cfg.get("metrics_keys", [])]
        self.metrics = Metrics()
        self.server = None                  # cổng mạng đang chạy, để /metrics báo số kết nối bị từ chối

    def identify(self, path, header):
        """(dự án, quyền) của người gọi; None cho đường dẫn không cần khoá. Chỉ cần phần đầu yêu cầu."""
        url = [p for p in path.split("/") if p]
        if url == ["v1", "health"]:
            return None
        if url == ["metrics"] and header and header.startswith("Bearer "):
            h = hash_key(header[7:].strip())
            if any(hmac.compare_digest(known, h) for known in self.metrics_keys):
                return OPERATOR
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
        if url == ["metrics"]:
            if method != "GET":
                raise HttpError(405, "phương thức không hỗ trợ")
            return 200, self.metrics.render(self.db, tenant, self.server)     # chuỗi: trả dạng văn bản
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
                                     partition_by=body.get("partition_by"), ttl=body.get("ttl", False))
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
            return 200, dict(changes=encode_changes(rows), labels=col.labels_of(rows), seq=col.store.seq, meta=dict(
                dim=col.dim, columns=col.columns, ttl=col.schema.ttl, programs=col.meta.get("programs") or {},
                normalize=bool(col.meta.get("normalize")), scale=col.scale, segment_rows=col.seg_rows,
                lineage=col.meta.get("lineage"), embedder=col.meta.get("embedder"),
                partition_by=col.meta.get("partition_by")))
        if method == "GET" and action == "programs":
            self.need(role, "read")
            return 200, dict(programs=col.programs())
        if method != "POST":
            raise HttpError(405, "phương thức không hỗ trợ")
        if action == "search":
            self.need(role, "read")
            flags = bool_flags(body, refine=True, rerank=False, with_text=False)
            texts = body["texts"] if "texts" in body else [body["text"]] if "text" in body else None
            results = self.text.search(col, texts, body.get("k", 10), body.get("filter"),
                                       candidates=body.get("candidates"), vectors=vectors_from(body, col.dim),
                                       **flags, **chosen(body, SEARCH_OPTIONS))
            if any(key in body for key in ("texts", "vectors", "vectors_b64")):
                return 200, dict(results=results)
            return 200, dict(hits=results[0])
        if action == "keywords":
            self.need(role, "read")
            flags = bool_flags(body, refine=True, with_text=False, hybrid=False)
            unused = sorted(name for name in SEARCH_ONLY if body.get(name) is not None)
            if unused:
                raise BadRequest(f"keywords không dùng được {', '.join(unused)}")
            options = chosen(body, ("vector_weight", "keyword_weight", "coarse", "probe", "exclude_ids"))
            hits = self.text.keyword_search(col, body.get("query"), body.get("k", 10), body.get("filter"),
                                            mode=body.get("mode", "any"), vectors=vectors_from(body, col.dim),
                                            **flags, **options)
            return 200, dict(hits=hits)
        if action == "upsert":
            self.need(role, "write")
            ids, vecs, cols, texts, ttl_s = rows_from(body, col.dim)
            return 200, self.text.upsert(col, ids, texts, cols, vecs, ttl_s)
        if action == "add_if_new":
            self.need(role, "write")
            ids, vecs, cols, texts, ttl_s = rows_from(body, col.dim)
            return 200, self.text.add_if_new(col, ids, body.get("min_score"), texts, cols, vecs, ttl_s,
                                             body.get("filter"), body.get("same", []))
        if action == "set_program":
            self.need(role, "admin")
            return 200, col.set_program(body.get("name"), body.get("source"))
        if action == "drop_program":
            self.need(role, "admin")
            try:
                col.drop_program(body.get("name"))
            except KeyError as e:
                raise HttpError(404, str(e.args[0])) from None
            return 200, dict(dropped=body.get("name"))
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
        if action == "graph":
            self.need(role, "admin")
            if bool_flags(body, drop=False)["drop"]:
                col.drop_graph()
                return 200, dict(graph=None)
            return 200, dict(graph=col.build_graph())
        if action == "backup":
            self.need(role, "admin")
            if self.backup_dir is None:
                raise HttpError(400, "máy chủ chưa cấu hình backup_dir")
            label = check_name("bản sao lưu", body.get("label") or time.strftime("%Y%m%d-%H%M%S"))
            return 200, self.db.backup(tenant, rest[0], self.backup_dir / tenant / rest[0] / label)
        raise HttpError(404, "không có thao tác này")


class Front:
    """Nối cổng mạng (wire.py) với Api: kiểm khoá và giới hạn trước khi nhận thân, đổi lỗi thành mã HTTP, ghi số đo."""

    def __init__(self, api, max_body):
        self.api, self.max_body = api, max_body

    def admit(self, request):
        who = self.api.identify(request.path, request.headers.get("authorization"))
        if request.length > self.max_body:
            raise HttpError(413, "thân yêu cầu quá lớn")
        return who

    def answer(self, request, who, raw):
        try:
            try:
                body = json.loads(raw) if raw else {}
            except (json.JSONDecodeError, RecursionError):
                raise HttpError(400, "thân không phải JSON") from None
            if not isinstance(body, dict):
                raise HttpError(400, "thân phải là đối tượng JSON")
            query = parse_qs(request.query) if request.query else {}
            status, obj = self.api.handle(request.method, request.path, query, body, who)
            if isinstance(obj, str):
                return status, obj.encode(), METRICS_TYPE
            return status, json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode(), wire.JSON_TYPE
        except HttpError as e:
            error = e
        except (BadRequest, ValueError, TypeError, KeyError, OverflowError) as e:
            error = HttpError(400, str(e))
        except Unavailable as e:
            error = HttpError(503, str(e))
        except Exception as e:                       # lỗi máy chủ: trả 500 và ghi đủ dấu vết
            K.log("lỗi máy chủ", traceback.format_exc())
            error = HttpError(500, f"lỗi máy chủ: {e!r}")
        return wire.error_reply(error)

    def observe(self, request, who, status, seconds):
        action = "other" if request is None else action_of(request.method, request.path)
        tenant = "" if who is None or who[0] is None else who[0]     # "": chưa xác thực hoặc người vận hành
        self.api.metrics.observe(tenant, action, status, seconds)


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
                                     lineage=m["lineage"], partition_by=m.get("partition_by"),
                                     ttl=m.get("ttl", False))
            elif col.meta.get("lineage") != m["lineage"]:
                raise BadRequest(f"nguồn của {name} không còn là dữ liệu đã chép (bị tạo lại hoặc khôi phục); "
                                 "xoá bản sao để chép lại từ đầu")
            if col.meta.get("embedder") != m.get("embedder"):     # máy chủ ghi nhận mô hình ở lô văn bản đầu
                col.set_meta(embedder=m.get("embedder"))
            col.replace_programs(m.get("programs"))
            rows = decode_changes(page["changes"])
            total += col.apply_changes(rows, m["scale"], page.get("labels"))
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


def serve(cfg, ready=None):
    check_config(cfg)
    if cfg.get("full_speed", True):
        try:
            full_speed()
        except OSError as e:      # chỉ mất tốc độ, máy chủ vẫn phục vụ đúng
            K.log("không tắt được chế độ bóp tốc độ của Windows, máy chủ có thể chạy chậm:", e)
    tls =wire.tls_context(cfg.get("tls_cert"), cfg.get("tls_key"))    # chứng chỉ sai phải lộ ra trước khi mở dữ liệu
    text = None
    if "models" in cfg:     # nạp trước CSDL: hạn mức card của chỉ mục tính từ phần còn trống sau khi mô hình đã nạp
        from .models import load
        text = TextSearch(*load(cfg["models"], cfg.get("gpu", 0)))
    db = open_database(cfg)
    stop = threading.Event()
    followers = []
    try:
        api = Api(cfg, db, text)
        front = Front(api, int(cfg.get("max_body_mb", 256)) << 20)
        with wire.HttpServer((cfg.get("host", "127.0.0.1"), int(cfg.get("port", 7700))), front,
                             idle=float(cfg.get("socket_timeout_s", 60)), body=float(cfg.get("body_timeout_s", 600)),
                             tls=tls, max_connections=cfg.get("max_connections", 1024)) as httpd:
            api.server = httpd
            for spec in cfg.get("follow", []):
                followers.append(Follower(db, spec, stop))
                followers[-1].start()
            if ready is not None:
                ready(httpd, db, followers)
            httpd.serve_forever()
    finally:
        stop.set()
        for f in followers:
            f.join()
        db.close()
