"""Thư viện gọi máy chủ SynVec qua HTTP (chỉ dùng thư viện chuẩn + NumPy).

    c = Client("http://127.0.0.1:7700", key)
    c.create("kb", dim=768, columns=["nam", "xa"])
    c.upsert("kb", ids, vectors, columns={"nam": [...], "xa": [...]})
    c.search("kb", vector, k=10, filter={"nam": [2010, 2020]})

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

    def create(self, name, dim=None, columns=(), normalize=False, scale=None, segment_rows=None, partition_by=None):
        return self.call("POST", "/v1/collections", dict(name=name, dim=dim, columns=list(columns),
                                                         normalize=normalize, scale=scale, segment_rows=segment_rows,
                                                         partition_by=partition_by))

    def list(self):
        return self.call("GET", "/v1/collections")["collections"]

    def info(self, name):
        return self.call("GET", self._col(name))

    def drop(self, name):
        return self.call("DELETE", self._col(name))

    def upsert(self, name, ids, vectors=None, columns=None, texts=None):
        """vectors None: máy chủ tạo vector từ texts."""
        # operator.index: nhận số nguyên NumPy, từ chối số thực thay vì cắt phần lẻ
        body = dict(ids=[index(i) for i in ids])
        if vectors is not None:
            body["vectors_b64"] = b64(vectors)
        if texts is not None:
            body["texts"] = list(texts)
        if columns:
            body["columns"] = {k: [index(x) for x in v] for k, v in columns.items()}
        return self.call("POST", self._col(name, "upsert"), body)

    def delete(self, name, ids):
        return self.call("POST", self._col(name, "delete"), dict(ids=[index(i) for i in ids]))

    def search(self, name, vector=None, k=10, filter=None, refine=True, text=None, **options):
        """Gửi vector, text, hoặc cả hai (tìm theo vector, xếp hạng lại theo text). options: rerank, candidates,
        with_text, và hai cách tìm gần đúng coarse (qua chỉ mục 1 bit), probe (chỉ quét vài cụm)."""
        body = dict(options, k=k, filter=filter, refine=refine)
        if vector is not None:
            body["vector_b64"] = b64(np.asarray(vector, np.float32)[None])
        if text is not None:
            body["text"] = text
        return self.call("POST", self._col(name, "search"), body)["hits"]

    def search_many(self, name, vectors=None, k=10, filter=None, refine=True, texts=None, **options):
        body = dict(options, k=k, filter=filter, refine=refine)
        if vectors is not None:
            body["vectors_b64"] = b64(vectors)
        if texts is not None:
            body["texts"] = list(texts)
        return self.call("POST", self._col(name, "search"), body)["results"]

    def keyword_search(self, name, query, k=10, filter=None, mode="any", vector=None, **options):
        """Tìm từ khoá trong văn bản đi kèm (mode "any": khớp một từ là đủ; "all": khớp mọi từ). Gửi thêm `vector`
        thì tìm lai (trộn thứ hạng); options: with_text, vector_weight, keyword_weight, hybrid, refine."""
        body = dict(options, query=query, k=k, filter=filter, mode=mode)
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

    def backup(self, name, label=None):
        return self.call("POST", self._col(name, "backup"), dict(label=label))

    def changes(self, name, since, limit=5000):
        return self.call("GET", self._col(name, "changes") + f"?since={int(since)}&limit={int(limit)}")
