"""Thư viện gọi máy chủ SynVec qua HTTP (chỉ dùng thư viện chuẩn + NumPy).

    c = Client("http://127.0.0.1:7700", key)
    c.create("kb", dim=768, columns=["nam", "xa"])
    c.upsert("kb", ids, vectors, columns={"nam": [...], "xa": [...]})
    c.search("kb", vector, k=10, filter={"nam": [2010, 2020]})

Cột chữ, cột nhãn, hết hạn và chương trình điểm:
    c.create("nho", dim=768, columns=["nam", {"name": "nguoi", "type": "text"}, {"name": "the", "type": "tags"}],
             ttl=True)
    c.upsert("nho", ids, vectors, columns={"nguoi": [...], "the": [["a", "b"], ...]}, ttl_s=3600)
    c.add_if_new("nho", ids, vectors, min_score=0.95, same=["nguoi"])
    c.set_program("nho", "moi", "def diem(sim: f32, nam: i32) -> f32:\n    return sim + 0.01 * f32(nam - 2000)\n")
    c.search("nho", vector, k=5, program="moi", group_by="nguoi", exclude_ids=[1, 2])

Máy chủ có mô hình (mục "models") thì làm việc bằng văn bản được:
    c.create("tai-lieu")
    c.upsert("tai-lieu", ids, texts=["đoạn văn 1", "đoạn văn 2"])
    c.search("tai-lieu", text="câu hỏi", k=5, rerank=True, with_text=True)
"""
import base64
import http.client
import json
import threading
from operator import index
from urllib.parse import quote, urlparse

import numpy as np


class SynVecError(Exception):
    def __init__(self, status, message):
        super().__init__(f"{status}: {message}")
        self.status = status


def b64(vectors):
    return base64.b64encode(np.ascontiguousarray(vectors, "<f4").tobytes()).decode()


def plain(value):
    """Số / mảng NumPy (kể cả trong list, dict) -> kiểu Python để ghi JSON."""
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [plain(x) for x in value]
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    return value


def column_value(x):
    """Giá trị một ô: số nguyên, nhãn chữ, danh sách nhãn hoặc None."""
    if x is None or isinstance(x, str):
        return x
    if isinstance(x, (list, tuple, np.ndarray)):
        return plain(list(x))
    return index(x)             # nhận số nguyên NumPy, từ chối số thực thay vì cắt phần lẻ


def search_options(options):
    out = plain(options)
    if options.get("exclude_ids") is not None:
        out["exclude_ids"] = [index(i) for i in options["exclude_ids"]]     # nhận cả set
    return out


class Client:
    """Giữ một kết nối HTTP/1.1 cho mỗi luồng (đỡ ~2 ms mỗi câu so với mở kết nối mới)."""

    def __init__(self, url, key, timeout=60.0):
        u = urlparse(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError(f"địa chỉ máy chủ không hợp lệ: {url}")
        self.url, self.key, self.timeout = url.rstrip("/"), key, timeout
        self.scheme, self.host, self.port = u.scheme, u.hostname, u.port
        self.prefix = u.path.rstrip("/")
        self.local = threading.local()
        self.lock = threading.Lock()
        self.conns = set()

    def _connect(self):
        kind = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        self.local.conn = kind(self.host, self.port, timeout=self.timeout)
        with self.lock:
            self.conns.add(self.local.conn)
        return self.local.conn

    def _drop(self, conn):
        conn.close()
        self.local.conn = None
        with self.lock:
            self.conns.discard(conn)

    def close(self):
        """Đóng mọi kết nối của đối tượng này (ở mọi luồng)."""
        with self.lock:
            conns, self.conns = self.conns, set()
        for c in conns:
            c.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def call(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        headers = {"Authorization": f"Bearer {self.key}"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        conn = getattr(self.local, "conn", None)
        reused = conn is not None
        while True:
            conn = conn or self._connect()
            try:
                conn.request(method, self.prefix + path, body=data, headers=headers)
                r = conn.getresponse()
                raw = r.read()
                break
            except (http.client.HTTPException, ConnectionError):
                self._drop(conn)
                conn = None
                if not reused:                 # chỉ thử lại khi kết nối cũ đã bị máy chủ đóng
                    raise
                reused = False
        if r.will_close:
            self._drop(conn)
        if r.status >= 400:
            try:
                msg = json.loads(raw)["error"]
            except (ValueError, KeyError):
                msg = raw.decode(errors="replace")
            raise SynVecError(r.status, msg)
        return json.loads(raw)

    def _col(self, name, action=""):
        return f"/v1/collections/{quote(name)}" + (f"/{action}" if action else "")

    def health(self):
        return self.call("GET", "/v1/health")

    def create(self, name, dim=None, columns=(), normalize=False, scale=None, segment_rows=None, partition_by=None,
               ttl=False):
        """columns: tên cột số nguyên, hoặc {"name", "type": "text" | "tags"[, "max"]}. ttl: cho ghi kèm hạn sống."""
        return self.call("POST", "/v1/collections", dict(name=name, dim=dim, columns=list(columns),
                                                         normalize=normalize, scale=scale, segment_rows=segment_rows,
                                                         partition_by=partition_by, ttl=ttl))

    def list(self):
        return self.call("GET", "/v1/collections")["collections"]

    def info(self, name):
        return self.call("GET", self._col(name))

    def drop(self, name):
        return self.call("DELETE", self._col(name))

    @staticmethod
    def _rows(ids, vectors, columns, texts, ttl_s):
        body = dict(ids=[index(i) for i in ids])
        if vectors is not None:
            body["vectors_b64"] = b64(vectors)
        if texts is not None:
            body["texts"] = list(texts)
        if columns:
            body["columns"] = {k: [column_value(x) for x in v] for k, v in columns.items()}
        if ttl_s is not None:
            body["ttl_s"] = plain(ttl_s)
        return body

    def upsert(self, name, ids, vectors=None, columns=None, texts=None, ttl_s=None):
        """vectors None: máy chủ tạo vector từ texts. ttl_s: số giây sống (một số hoặc danh sách)."""
        return self.call("POST", self._col(name, "upsert"), self._rows(ids, vectors, columns, texts, ttl_s))

    def add_if_new(self, name, ids, vectors=None, min_score=None, columns=None, texts=None, ttl_s=None, filter=None,
                   same=()):
        """Chỉ ghi hàng chưa có id đó và chưa có hàng giống (điểm >= min_score) trong các hàng thoả filter và cùng giá
        trị ở các cột same. Trả {"added": [id], "duplicates": {id: id đã có}, ...}. Gửi lại sau khi đứt kết nối thì
        hàng đã ghi lần đầu được báo là trùng."""
        body = dict(self._rows(ids, vectors, columns, texts, ttl_s), min_score=plain(min_score),
                    filter=plain(filter), same=list(same))
        out = self.call("POST", self._col(name, "add_if_new"), body)
        out["duplicates"] = {int(k): v for k, v in out["duplicates"].items()}     # khoá JSON luôn là chuỗi
        return out

    def set_program(self, name, program, source):
        """Đăng ký (hoặc thay) một chương trình điểm (quyền admin)."""
        return self.call("POST", self._col(name, "set_program"), dict(name=program, source=source))

    def drop_program(self, name, program):
        return self.call("POST", self._col(name, "drop_program"), dict(name=program))

    def programs(self, name):
        """{tên chương trình: {"source", "args"}}."""
        return self.call("GET", self._col(name, "programs"))["programs"]

    def delete(self, name, ids):
        return self.call("POST", self._col(name, "delete"), dict(ids=[index(i) for i in ids]))

    def search(self, name, vector=None, k=10, filter=None, refine=True, text=None, **options):
        """Gửi vector, text, hoặc cả hai (tìm theo vector, xếp hạng lại theo text). options: rerank, candidates,
        with_text, min_score, group_by, diversity, exclude_ids, program, args, và ba cách tìm gần đúng coarse (qua
        chỉ mục 1 bit), probe (chỉ quét vài cụm), graph (đi đồ thị, sau build_graph)."""
        body = dict(search_options(options), k=k, filter=plain(filter), refine=refine)
        if vector is not None:
            body["vector_b64"] = b64(np.asarray(vector, np.float32)[None])
        if text is not None:
            body["text"] = text
        return self.call("POST", self._col(name, "search"), body)["hits"]

    def search_many(self, name, vectors=None, k=10, filter=None, refine=True, texts=None, **options):
        body = dict(search_options(options), k=k, filter=plain(filter), refine=refine)
        if vectors is not None:
            body["vectors_b64"] = b64(vectors)
        if texts is not None:
            body["texts"] = list(texts)
        return self.call("POST", self._col(name, "search"), body)["results"]

    def keyword_search(self, name, query, k=10, filter=None, mode="any", vector=None, **options):
        """Tìm từ khoá trong văn bản đi kèm (mode "any": khớp một từ là đủ; "all": khớp mọi từ). Gửi thêm `vector`
        thì tìm lai (trộn thứ hạng); options: with_text, vector_weight, keyword_weight, hybrid, refine,
        exclude_ids."""
        body = dict(search_options(options), query=query, k=k, filter=plain(filter), mode=mode)
        if vector is not None:
            body["vector_b64"] = b64(np.asarray(vector, np.float32)[None])
        return self.call("POST", self._col(name, "keywords"), body)["hits"]

    def snapshot(self, name):
        return self.call("POST", self._col(name, "snapshot"), {})

    def compact(self, name):
        return self.call("POST", self._col(name, "compact"), {})

    def cluster(self, name, clusters=None, groups=None):
        """Gom cụm để tìm với probe (quyền admin). clusters None: tự chọn theo số hàng; 0: bỏ gom cụm."""
        return self.call("POST", self._col(name, "cluster"), dict(clusters=clusters, groups=groups))

    def build_graph(self, name, drop=False):
        """Dựng chỉ mục đồ thị trên card để tìm với graph (quyền admin); drop=True: gỡ. Dựng lâu hơn timeout mặc
        định với bộ lớn (1 triệu hàng khoảng 2-3 phút) nên tăng timeout của Client."""
        return self.call("POST", self._col(name, "graph"), dict(drop=drop))["graph"]

    def backup(self, name, label=None):
        return self.call("POST", self._col(name, "backup"), dict(label=label))

    def changes(self, name, since, limit=5000):
        return self.call("GET", self._col(name, "changes") + f"?since={int(since)}&limit={int(limit)}")
