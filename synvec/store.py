"""Kho bền của một bộ sưu tập: SQLite (WAL, synchronous=FULL). Đây là nguồn sự thật; chỉ mục 8 bit dựng lại được.

Bảng rows giữ trạng thái mới nhất của từng id (vector, cột lọc, văn bản đi kèm nếu có) kèm seq (số thứ tự thay đổi, tăng dần, không lặp).
Xoá = bia mộ (deleted=1, vec rỗng) để bản sao ở máy khác cũng thấy lệnh xoá. Nhờ seq, ba việc dùng chung một cách:
  - khôi phục: ảnh chụp ở seq S + mọi hàng có seq > S;
  - chép sang máy khác: máy theo hỏi "các thay đổi sau seq S";
  - sao lưu: SQLite online backup.
"""
import json
import sqlite3
import threading

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS rows(id INTEGER PRIMARY KEY, seq INTEGER NOT NULL UNIQUE, deleted INTEGER NOT NULL,
                                vec BLOB, cols BLOB, txt TEXT);
"""


class Store:
    def __init__(self, path):
        self.path = path
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.lock = threading.Lock()          # một người ghi; đọc dùng kết nối riêng (read_conn)
        self.reader, self.reader_lock = None, threading.Lock()      # đọc văn bản không chờ người ghi fsync
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.executescript(SCHEMA)
            if "txt" not in [c[1] for c in self.db.execute("PRAGMA table_info(rows)")]:     # tệp tạo trước khi có văn bản
                self.db.execute("ALTER TABLE rows ADD COLUMN txt TEXT")
            self.seq = self.db.execute("SELECT COALESCE(MAX(seq), 0) FROM rows").fetchone()[0]
        except BaseException:
            self.db.close()
            raise

    def read_conn(self):
        return sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)

    def get_meta(self):
        return {k: json.loads(v) for k, v in self.db.execute("SELECT key, value FROM meta")}

    def set_meta(self, **values):
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                for k, v in values.items():
                    self.db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (k, json.dumps(v)))
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

    def write(self, upserts, deletes):
        """upserts: list (id, vec float32[dim], cols int32[ncols], văn bản|None); deletes: list id.
        Ghi bền rồi trả về (seq của từng upsert, danh sách (id, seq) đã xoá thật)."""
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                seq, seqs, gone = self.seq, [], []
                for rid, vec, cols, txt in upserts:
                    seq += 1
                    self.db.execute("INSERT OR REPLACE INTO rows VALUES (?, ?, 0, ?, ?, ?)",
                                    (int(rid), seq, np.ascontiguousarray(vec, "<f4").tobytes(),
                                     np.ascontiguousarray(cols, "<i4").tobytes(), txt))
                    seqs.append(seq)
                for rid in deletes:
                    hit = self.db.execute("SELECT 1 FROM rows WHERE id = ? AND deleted = 0", (int(rid),)).fetchone()
                    if hit:
                        seq += 1
                        self.db.execute("UPDATE rows SET seq = ?, deleted = 1, vec = NULL, cols = NULL, txt = NULL WHERE id = ?",
                                        (seq, int(rid)))
                        gone.append((int(rid), seq))
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
            self.seq = seq
            return seqs, gone

    def apply(self, changes):
        """Bản sao: ghi đúng các thay đổi của máy chủ (giữ nguyên seq).
        changes: list (id, seq, deleted, vec, cols, văn bản)."""
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                for rid, seq, deleted, vec, cols, txt in changes:
                    if seq <= self.seq:
                        continue
                    self.db.execute("INSERT OR REPLACE INTO rows VALUES (?, ?, ?, ?, ?, ?)",
                                    (int(rid), int(seq), int(deleted),
                                     None if deleted else np.ascontiguousarray(vec, "<f4").tobytes(),
                                     None if deleted else np.ascontiguousarray(cols, "<i4").tobytes(),
                                     None if deleted else txt))
                    self.seq = max(self.seq, int(seq))
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

    def changes(self, since, limit, conn=None):
        """Các hàng có seq > since, theo seq tăng: list (id, seq, deleted, vec bytes|None, cols bytes|None, văn bản)."""
        conn = conn or self.db
        return conn.execute("SELECT id, seq, deleted, vec, cols, txt FROM rows WHERE seq > ? ORDER BY seq LIMIT ?",
                            (int(since), int(limit))).fetchall()

    def texts(self, ids):
        """{id: văn bản} của các id còn sống và có văn bản (bản mới nhất đã ghi bền)."""
        ids, out = list(ids), {}
        with self.reader_lock:
            if self.reader is None:
                self.reader = self.read_conn()
            for lo in range(0, len(ids), 30000):        # SQLite giới hạn số tham số của một câu lệnh
                part = ids[lo:lo + 30000]
                out.update(self.reader.execute(
                    f"SELECT id, txt FROM rows WHERE id IN ({','.join('?' * len(part))}) AND deleted = 0 "
                    "AND txt IS NOT NULL", part))
        return out

    def count(self):
        return self.db.execute("SELECT COUNT(*) FROM rows WHERE deleted = 0").fetchone()[0]

    def backup(self, dest):
        """Bản sao nhất quán của tệp SQLite (online backup, không chặn đọc)."""
        out = sqlite3.connect(str(dest))
        try:
            with self.lock:
                self.db.backup(out)
        finally:
            out.close()

    def close(self):
        with self.reader_lock:
            if self.reader is not None:
                self.reader.close()
                self.reader = None
        self.db.close()
