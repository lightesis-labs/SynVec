"""Kho bền của một bộ sưu tập: SQLite (WAL, synchronous=FULL). Đây là nguồn sự thật; chỉ mục 8 bit dựng lại được.

Bảng rows giữ trạng thái mới nhất của từng id (vector, cột lọc, văn bản đi kèm nếu có) kèm seq (số thứ tự thay đổi, tăng dần, không lặp).
Bảng labels giữ số thứ tự của mọi nhãn chữ (cột text/tags lưu số này trong cols); chỉ thêm, ghi cùng giao dịch với
hàng dùng nó.
Xoá = bia mộ (deleted=1, vec rỗng) để bản sao ở máy khác cũng thấy lệnh xoá. Nhờ seq, ba việc dùng chung một cách:
  - khôi phục: ảnh chụp ở seq S + mọi hàng có seq > S;
  - chép sang máy khác: máy theo hỏi "các thay đổi sau seq S";
  - sao lưu: SQLite online backup.
Tìm từ khoá: bảng ảo FTS5 `fts` (rowid = id) giữ chỉ mục chữ của mọi văn bản còn sống, cập nhật trong CÙNG giao dịch
với bảng rows nên không bao giờ lệch. Bảng này chỉ là chỉ mục: mất hay thiếu thì dựng lại từ rows khi mở (tệp cũ
chưa có cũng được dựng ở lần mở đầu). Bộ tách từ unicode61 bỏ dấu và hoa/thường theo Unicode, không phụ thuộc ngôn
ngữ; nó không tách được chữ viết không có dấu cách (Hán, Nhật, Thái) và không gộp đ với d.
Vector của lô lớn (từ FILE_ROWS hàng và FILE_BYTES byte) không nằm trong SQLite mà ghi MỘT lần vào tệp nối đuôi
`vectors_<G>.bin` cạnh data.db; cột vec khi đó là số nguyên G << 44 | vị trí byte. Tệp được fsync xong TRƯỚC khi
COMMIT, nên hàng nào đã commit thì vector của nó đã bền; bị ngắt trước COMMIT chỉ để lại byte thừa không ai trỏ tới.
Byte thừa (lô hỏng, hàng bị ghi đè hay xoá) được gom lại bằng reclaim(). Lô nhỏ vẫn để vector trong SQLite vì một
lần fsync rẻ hơn hai.
"""
import json
import os
import re
import sqlite3
import threading
from pathlib import Path

import numpy as np

FILE_ROWS = 512                    # lô ít hàng hơn thì fsync thêm một tệp tốn hơn phần tiết kiệm được
FILE_BYTES = 1 << 20
FILE_SLACK = 64 << 20              # chưa thừa quá mức này (cộng nửa dữ liệu sống) thì không đáng gom
OFFSET_BITS = 44
VEC_FILE = re.compile(r"vectors_(\d+)\.bin")
RECLAIM_ROWS = 5000                # số hàng xét trong một lần giữ khoá ghi khi gom
# Ghi kèm vào meta `dim` từ lần đầu có vector nằm ngoài SQLite. SynVec bản trước đó int() giá trị này nên từ chối mở,
# thay vì mở được rồi sao lưu thiếu toàn bộ vector mà không báo gì.
NEEDS = " (can SynVec moi hon: vector nam trong tep vectors_*.bin)"


def _dim(value):
    return int(value.split()[0]) if type(value) is str else value


class MissingVectors(sqlite3.DatabaseError):
    """Một hàng trỏ tới vector không có trong tệp vectors_*.bin: thiếu tệp hoặc tệp bị cụt."""


def vector_files(folder):
    """[(G, đường dẫn)] của các tệp vector trong thư mục, G tăng dần."""
    found = ((VEC_FILE.fullmatch(p.name), p) for p in Path(folder).iterdir())
    return sorted((int(m[1]), p) for m, p in found if m)


class _Append:
    """Một lượt ghi vector xuống tệp, chạy song song với phần ghi SQLite. wait() xong mới được COMMIT."""

    def __init__(self, f, vecs, folder):
        self.error = None
        self.thread = threading.Thread(target=self._run, args=(f, vecs, folder), name="synvec-vectors")
        self.thread.start()

    def _run(self, f, vecs, folder):
        try:
            data = np.empty((len(vecs), len(vecs[0])), "<f4")
            for i, v in enumerate(vecs):
                data[i] = v
            left = memoryview(data).cast("B")
            while len(left):
                left = left[f.write(left):]
            os.fsync(f.fileno())
            if folder is not None and os.name != "nt":      # tệp mới: tên tệp cũng phải bền
                fd = os.open(folder, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        except BaseException as e:
            self.error = e

    def wait(self):
        self.thread.join()
        if self.error is not None:
            raise self.error


class _VectorFiles:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.gen = None                       # tệp đang nối đuôi
        self.f = None
        self.named = False                    # tên tệp đang nối đuôi đã bền chưa
        self.read_lock = threading.Lock()     # người đọc giữ từ lúc SELECT tới lúc đọc xong; gom giữ khi xoá tệp cũ

    def append(self, vecs):
        """(lượt ghi, giá trị cột vec của từng hàng). Gọi dưới khoá ghi của Store."""
        if self.f is None:
            if self.gen is None:
                have = vector_files(self.folder)
                self.gen = have[-1][0] if have else 1
            self.f = open(self.folder / f"vectors_{self.gen}.bin", "ab", buffering=0)
            self.named = False
        start, size = self.f.seek(0, os.SEEK_END), 4 * len(vecs[0])
        if start + len(vecs) * size >= 1 << OFFSET_BITS:
            raise OSError(f"tệp {self.f.name} vượt giới hạn 16 TB")
        base = (self.gen << OFFSET_BITS) + start
        job = _Append(self.f, vecs, None if self.named else self.folder)
        return job, [base + i * size for i in range(len(vecs))]

    def read(self, refs, size):
        """{giá trị cột vec: bytes của vector}. Các vector nằm liền nhau được đọc trong một lần."""
        out, refs = {}, sorted(set(refs))
        i = 0
        while i < len(refs):
            gen, start = refs[i] >> OFFSET_BITS, refs[i] & ((1 << OFFSET_BITS) - 1)
            path = self.folder / f"vectors_{gen}.bin"
            try:
                f = open(path, "rb")
            except FileNotFoundError:
                raise MissingVectors(f"thiếu tệp {path.name}") from None
            with f:
                while i < len(refs) and refs[i] >> OFFSET_BITS == gen:
                    j = i + 1
                    while j < len(refs) and refs[j] == refs[j - 1] + size:
                        j += 1
                    f.seek(refs[i] & ((1 << OFFSET_BITS) - 1))
                    buf = f.read((j - i) * size)
                    if len(buf) != (j - i) * size:
                        raise MissingVectors(f"tệp {path.name} bị cụt")
                    for n in range(i, j):
                        out[refs[n]] = buf[(n - i) * size:(n - i + 1) * size]
                    i = j
        return out

    def close(self):
        if self.f is not None:
            self.f.close()
            self.f = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS rows(id INTEGER PRIMARY KEY, seq INTEGER NOT NULL UNIQUE, deleted INTEGER NOT NULL,
                                vec BLOB, cols BLOB, txt TEXT);
CREATE TABLE IF NOT EXISTS labels(id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
"""


FTS_TOKENIZER = "unicode61 remove_diacritics 2"


def fts_query(terms, mode):
    """Câu MATCH an toàn từ các từ khoá thô: mỗi từ là một chuỗi trong ngoặc kép (toán tử AND/OR/NOT, dấu *, ngoặc
    người dùng gõ chỉ là chữ). mode "any": một từ khớp là đủ (xếp theo BM25); "all": phải khớp mọi từ."""
    if mode not in ("any", "all"):
        raise ValueError("mode phải là any hoặc all")
    quoted = ['"' + t.replace('"', '""') + '"' for t in terms]
    return (" OR " if mode == "any" else " AND ").join(quoted)


class Store:
    def __init__(self, path):
        self.path = path
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.lock = threading.Lock()          # một người ghi; đọc dùng kết nối riêng (read_conn)
        self.reader, self.reader_lock = None, threading.Lock()      # đọc văn bản không chờ người ghi fsync
        self.vectors = _VectorFiles(Path(path).parent)
        self.gc_lock = threading.Lock()       # gom tệp vector và sao lưu không chạy cùng lúc
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.executescript(SCHEMA)
            if "txt" not in [c[1] for c in self.db.execute("PRAGMA table_info(rows)")]:     # tệp tạo trước khi có văn bản
                self.db.execute("ALTER TABLE rows ADD COLUMN txt TEXT")
            self.has_fts = self._open_fts()
            self.seq = self.db.execute("SELECT COALESCE(MAX(seq), 0) FROM rows").fetchone()[0]
        except BaseException:
            self.db.close()
            raise

    def _open_fts(self):
        """Mở (hoặc dựng) chỉ mục từ khoá; False nếu bản SQLite này không có FTS5 (khi đó chỉ tìm từ khoá bị tắt)."""
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE name = 'fts'").fetchone():
            return True
        self.db.execute("BEGIN IMMEDIATE")
        try:
            self.db.execute(f"CREATE VIRTUAL TABLE fts USING fts5(txt, tokenize='{FTS_TOKENIZER}')")
            self.db.execute("INSERT INTO fts(rowid, txt) SELECT id, txt FROM rows WHERE deleted = 0 AND txt IS NOT NULL")
            self.db.execute("COMMIT")
        except sqlite3.OperationalError as e:
            self.db.execute("ROLLBACK")
            if "no such module" in str(e).lower():
                return False
            raise
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        return True

    def _index_text(self, rid, txt):
        """Đặt văn bản của id vào chỉ mục từ khoá (None: bỏ khỏi chỉ mục). Gọi trong giao dịch ghi."""
        if self.has_fts:
            self.db.execute("DELETE FROM fts WHERE rowid = ?", (int(rid),))
            if txt is not None:
                self.db.execute("INSERT INTO fts(rowid, txt) VALUES (?, ?)", (int(rid), txt))

    def keyword_ids(self, terms, mode, limit):
        """[(id, điểm BM25 càng lớn càng khớp)] của tối đa `limit` văn bản còn sống khớp các từ khoá, xếp (điểm giảm,
        id tăng). Không có từ nào tách được thành chữ thì danh sách rỗng."""
        if not self.has_fts:
            raise RuntimeError("bản SQLite này không có FTS5")
        with self.reader_lock:
            if self.reader is None:
                self.reader = self.read_conn()
            rows = self.reader.execute(
                "SELECT rowid, -bm25(fts) AS s FROM fts WHERE fts MATCH ? ORDER BY s DESC, rowid LIMIT ?",
                (fts_query(terms, mode), int(limit))).fetchall()
        return rows

    def read_conn(self):
        return sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)

    def get_meta(self):
        meta = {k: json.loads(v) for k, v in self.db.execute("SELECT key, value FROM meta")}
        if "dim" in meta:
            meta["dim"] = _dim(meta["dim"])
        return meta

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

    def labels(self):
        """[(số thứ tự, nhãn)] của mọi nhãn đã ghi."""
        return self.db.execute("SELECT id, name FROM labels").fetchall()

    def _start_vectors(self, vecs):
        """Lô đủ lớn: bắt đầu ghi vector xuống tệp, trả (lượt ghi, giá trị cột vec từng hàng); lô nhỏ: (None, None).
        Gọi dưới self.lock."""
        if len(vecs) < max(FILE_ROWS, 1) or len(vecs) * 4 * len(vecs[0]) < FILE_BYTES:
            return None, None
        return self.vectors.append(vecs)

    def _commit(self, job):
        if job is not None:
            job.wait()                        # vector phải bền trước khi có hàng trỏ tới nó
            self.vectors.named = True
            row = self.db.execute("SELECT value FROM meta WHERE key = 'dim'").fetchone()
            if row and not row[0].startswith('"'):
                self.db.execute("UPDATE meta SET value = ? WHERE key = 'dim'", (json.dumps(row[0] + NEEDS),))
        self.db.execute("COMMIT")

    def _abort(self, job):
        if job is not None:
            job.thread.join()                 # không nhả khoá ghi khi còn luồng đang nối vào tệp
        self.db.execute("ROLLBACK")

    def write(self, upserts, deletes, labels=()):
        """upserts: list (id, vec float32[dim], cols int32[ncols], văn bản|None); deletes: list id; labels: list
        (số thứ tự, nhãn) mới dùng trong lô.
        Ghi bền rồi trả về (seq của từng upsert, danh sách (id, seq) đã xoá thật)."""
        with self.lock:
            job, refs = self._start_vectors([u[1] for u in upserts])
            try:
                self.db.execute("BEGIN IMMEDIATE")
            except BaseException:
                if job is not None:
                    job.thread.join()
                raise
            try:
                seq, seqs, gone = self.seq, [], []
                # chỉ mục chữ đang trống (bộ chỉ có vector): khỏi xoá chữ cũ từng hàng, cho tới hàng đầu tiên có chữ
                no_text = self.has_fts and self.db.execute("SELECT 1 FROM fts LIMIT 1").fetchone() is None
                self.db.executemany("INSERT OR REPLACE INTO labels VALUES (?, ?)", labels)
                for i, (rid, vec, cols, txt) in enumerate(upserts):
                    seq += 1
                    self.db.execute("INSERT OR REPLACE INTO rows VALUES (?, ?, 0, ?, ?, ?)",
                                    (int(rid), seq,
                                     refs[i] if refs else np.ascontiguousarray(vec, "<f4").tobytes(),
                                     np.ascontiguousarray(cols, "<i4").tobytes(), txt))
                    if txt is not None or not no_text:
                        self._index_text(rid, txt)
                        no_text = False
                    seqs.append(seq)
                for rid in deletes:
                    hit = self.db.execute("SELECT 1 FROM rows WHERE id = ? AND deleted = 0", (int(rid),)).fetchone()
                    if hit:
                        seq += 1
                        self.db.execute("UPDATE rows SET seq = ?, deleted = 1, vec = NULL, cols = NULL, txt = NULL WHERE id = ?",
                                        (seq, int(rid)))
                        self._index_text(rid, None)
                        gone.append((int(rid), seq))
                self._commit(job)
            except BaseException:
                self._abort(job)
                raise
            self.seq = seq
            return seqs, gone

    def apply(self, changes, labels=()):
        """Bản sao: ghi đúng các thay đổi của máy chủ (giữ nguyên seq).
        changes: list (id, seq, deleted, vec, cols, văn bản)."""
        with self.lock:
            fresh = [c for c in changes if c[1] > self.seq]
            job, refs = self._start_vectors([c[3] for c in fresh if not c[2]])
            refs = iter(refs) if refs else None
            try:
                self.db.execute("BEGIN IMMEDIATE")
            except BaseException:
                if job is not None:
                    job.thread.join()
                raise
            try:
                seq_after = self.seq
                self.db.executemany("INSERT OR REPLACE INTO labels VALUES (?, ?)", labels)
                for rid, seq, deleted, vec, cols, txt in fresh:
                    stored = None
                    if not deleted:
                        stored = next(refs) if refs else np.ascontiguousarray(vec, "<f4").tobytes()
                    self.db.execute("INSERT OR REPLACE INTO rows VALUES (?, ?, ?, ?, ?, ?)",
                                    (int(rid), int(seq), int(deleted), stored,
                                     None if deleted else np.ascontiguousarray(cols, "<i4").tobytes(),
                                     None if deleted else txt))
                    self._index_text(rid, None if deleted else txt)
                    seq_after = max(seq_after, int(seq))
                self._commit(job)
            except BaseException:
                self._abort(job)
                raise
            self.seq = seq_after

    def _vector_bytes(self, conn):
        return 4 * _dim(json.loads(conn.execute("SELECT value FROM meta WHERE key = 'dim'").fetchone()[0]))

    def changes(self, since, limit, conn=None):
        """Các hàng có seq > since, theo seq tăng: list (id, seq, deleted, vec bytes|None, cols bytes|None, văn bản)."""
        conn = conn or self.db
        with self.vectors.read_lock:
            rows = conn.execute("SELECT id, seq, deleted, vec, cols, txt FROM rows WHERE seq > ? ORDER BY seq LIMIT ?",
                                (int(since), int(limit))).fetchall()
            refs = [r[3] for r in rows if type(r[3]) is int]
            if refs:
                got = self.vectors.read(refs, self._vector_bytes(conn))
                rows = [(*r[:3], got[r[3]], *r[4:]) if type(r[3]) is int else r for r in rows]
        return rows

    def reclaim(self, live_rows, force=False):
        """Gom các tệp vector khi phần không còn hàng nào trỏ tới đã nhiều: chép vector còn dùng sang tệp mới theo từng
        khúc (mỗi khúc một giao dịch, giữa hai khúc vẫn ghi được), rồi xoá tệp cũ. Bị ngắt ở đâu cũng được: hàng chưa
        chuyển vẫn trỏ vào tệp cũ còn nguyên, lần gom sau làm tiếp. True nếu đã gom."""
        if not self.gc_lock.acquire(blocking=False):
            return False
        try:
            files = vector_files(self.vectors.folder)
            if not files:
                return False
            size = self._vector_bytes(self.db)
            total = sum(p.stat().st_size for _, p in files)
            if not force and total <= 1.5 * live_rows * size + FILE_SLACK:
                return False
            with self.lock:
                self.vectors.close()
                self.vectors.gen = target = files[-1][0] + 1
            low = -(1 << 63)
            while low is not None:
                with self.lock:
                    page = self.db.execute(
                        "SELECT id, CASE WHEN typeof(vec) = 'integer' THEN vec END FROM rows "
                        "WHERE id >= ? ORDER BY id LIMIT ?", (low, RECLAIM_ROWS)).fetchall()
                    low = page[-1][0] + 1 if len(page) == RECLAIM_ROWS and page[-1][0] < (1 << 63) - 1 else None
                    old = [(rid, ref) for rid, ref in page if ref is not None and ref >> OFFSET_BITS < target]
                    if not old:
                        continue
                    got = self.vectors.read([ref for _, ref in old], size)
                    job, refs = self.vectors.append([np.frombuffer(got[ref], "<f4") for _, ref in old])
                    try:
                        self.db.execute("BEGIN IMMEDIATE")
                    except BaseException:
                        job.thread.join()
                        raise
                    try:
                        self.db.executemany("UPDATE rows SET vec = ? WHERE id = ?",
                                            [(new, rid) for new, (rid, _) in zip(refs, old)])
                        self._commit(job)
                    except BaseException:
                        self._abort(job)
                        raise
            with self.vectors.read_lock:
                for gen, p in files:
                    p.unlink()
            return True
        finally:
            self.gc_lock.release()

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
        """Bản sao nhất quán: tệp SQLite ở `dest` (online backup, không chặn đọc) và các tệp vector cạnh nó, chép tới
        đúng độ dài ở thời điểm chụp SQLite (tệp chỉ nối đuôi nên mọi hàng trong bản chụp trỏ vào trước mốc đó).
        Trả (seq của bản chụp, tổng số byte)."""
        with self.gc_lock:
            out = sqlite3.connect(str(dest))
            try:
                with self.lock:
                    self.db.backup(out)
                    seq = self.seq
                    sizes = [(p, p.stat().st_size) for _, p in vector_files(self.vectors.folder)]
            finally:
                out.close()
            for p, size in sizes:
                with open(p, "rb") as src, open(Path(dest).parent / p.name, "xb") as dst:
                    left = size
                    while left:
                        chunk = src.read(min(left, 8 << 20))
                        if not chunk:
                            raise MissingVectors(f"tệp {p.name} bị cụt")
                        dst.write(chunk)
                        left -= len(chunk)
                    dst.flush()
                    os.fsync(dst.fileno())
            return seq, Path(dest).stat().st_size + sum(size for _, size in sizes)

    def close(self):
        with self.reader_lock:
            if self.reader is not None:
                self.reader.close()
                self.reader = None
        self.vectors.close()
        self.db.close()
