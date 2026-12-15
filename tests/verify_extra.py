"""Ca kiểm thử độc lập thêm (QA): cố làm hỏng lọc, chương trình điểm, ghi có điều kiện, hết hạn, bản sao.

Chạy: python -m unittest discover -s tests -p verify_extra.py -v   (SYNVEC_TEST_GPU=none để chỉ CPU).
"""
import io
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from test_core import DIM, GPU, MODES, SCALE, Base, BadRequest, clustered
from test_filters import COLUMNS, TAGS, rows
from test_server import KEYS, Server, tenants
from oracle import Oracle
from synvec.client import Client, SynVecError

sys.stdout.reconfigure(encoding="utf-8")          # console Windows mặc định cp1252
ROOT = Path(__file__).resolve().parent.parent
LANGS = ["vi", "en", "fr", "de"]


def ids_of(hits):
    return [h["id"] for h in hits]


def pairs(hits):
    return [(h["id"], h["score"]) for h in hits]


def random_filter(rng, depth=0):
    kind = rng.integers(0, 9 if depth < 3 else 6)
    pick = lambda pool, n: [pool[i] for i in rng.choice(len(pool), n, replace=False)]  # noqa: E731
    if kind == 0:
        return {"g": int(rng.integers(0, 6))}
    if kind == 1:
        return {"g": {"in": [int(x) for x in rng.integers(-1, 7, rng.integers(0, 4))]}}
    if kind == 2:
        lo = int(rng.integers(0, 6))
        return {"g": {"not": [lo, lo + int(rng.integers(-1, 3))]}}
    if kind == 3:
        return {"lang": {"in": pick(LANGS + ["zz"], int(rng.integers(0, 4)))}}
    if kind == 4:
        return {"lang": {"not": pick(LANGS + ["zz"], 1)[0]}}
    if kind == 5:
        op = ["any", "all"][rng.integers(0, 2)]
        cond = {op: pick(TAGS + ["zz"], int(rng.integers(0, 4)))}
        return {"tags": {"not": cond} if rng.integers(0, 2) else cond}
    if kind == 6:
        return {"$not": random_filter(rng, depth + 1)}
    return {["$and", "$or"][kind - 7]: [random_filter(rng, depth + 1) for _ in range(rng.integers(0, 4))]}


class Fuzz(Base):
    def test_random_filters_through_overwrite_delete_compact_reopen(self):
        """Lọc ngẫu nhiên lồng nhau, đúng như oracle ở mọi chế độ, sau mỗi bước ghi đè / xoá / dọn / mở lại."""
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                rng = np.random.default_rng(11)
                db = self.open(name, gpu, budget, segment_rows=300)
                col = db.create("t", "c", DIM, COLUMNS, scale=SCALE)
                oracle = Oracle(COLUMNS, SCALE)

                def write(ids):
                    v, c = clustered(rng, len(ids)), rows(rng, len(ids))
                    col.upsert(ids, v, c)
                    oracle.upsert(ids, v, c)

                def delete(ids):
                    col.delete(ids)
                    oracle.delete(ids)

                def check(step):
                    for i in range(40):
                        flt = random_filter(rng)
                        q = clustered(rng, 1)[0]
                        k = int(rng.choice([1, 9, 1000]))
                        refine = bool(rng.integers(0, 2))
                        got = pairs(col.search(q, k, flt, refine))
                        want = [(h[0], h[1]) for h in oracle.search(q, k, flt, refine)]
                        self.assertEqual([g[0] for g in got], [w[0] for w in want],
                                         f"{step} #{i} k={k} refine={refine} {flt}")

                check("rỗng")
                write(list(range(1200)))
                check("ghi")
                write(rng.choice(1200, 400, replace=False).tolist())
                delete(list(range(300, 600)))              # một đoạn gần như toàn hàng chết
                check("ghi đè + xoá")
                col.compact()
                check("dọn")
                col.snapshot()
                write(list(range(5000, 5100)))
                db.close()
                db = self.open(name, gpu, budget, segment_rows=300)
                col = db.get("t", "c")
                check("mở lại từ ảnh chụp")
                delete(list(oracle.rows))
                check("xoá sạch")
                col.compact()
                check("dọn sau khi xoá sạch")

    def test_filter_limits(self):
        col = self.open("lim").create("t", "c", 8, COLUMNS, scale=SCALE)
        v = np.eye(8, dtype=np.float32)
        col.upsert(list(range(8)), v, [{"g": i, "lang": "vi", "tags": ["a"]} for i in range(8)])
        outcomes = {}
        for label, flt in {
            "not x11": _nest(11, lambda f: {"$not": f}),
            "not x50": _nest(50, lambda f: {"$not": f}),
            "not x5000": _nest(5000, lambda f: {"$not": f}),
            "or x2000 con": {"$or": [{"g": 1}] * 2000},
            "in 10000 giá trị": {"g": {"in": list(range(10_000))}},
            "in 10001 giá trị": {"g": {"in": list(range(10_001))}},
            "range rất lớn": {"g": [-10 ** 30, 10 ** 30]},
            "in số rất lớn": {"g": {"in": [10 ** 30, 3]}},
            "so bằng số rất lớn": {"g": 10 ** 30},
            "tags all 100 nhãn": {"tags": {"all": [str(i) for i in range(100)]}},
            "cột lạ": {"khong-co": 1},
            "toán tử lạ": {"g": {"gt": 1}},
            "$or không phải list": {"$or": {"g": 1}},
            "lang là số": {"lang": 1},
            "g là chuỗi": {"g": "1"},
            "g là bool": {"g": True},
            "g là float": {"g": 1.5},
        }.items():
            try:
                outcomes[label] = ids_of(col.search(v[3], 8, flt))[:8]
            except BadRequest as e:
                outcomes[label] = f"BadRequest: {e}"[:90]
            except Exception as e:                        # lỗi ngoài BadRequest = lỗi 500 / hỏng
                outcomes[label] = f"LỖI LẠ {type(e).__name__}: {e}"[:120]
        for label, out in outcomes.items():
            print(f"    [giới hạn] {label}: {out}")
        self.assertFalse([k for k, o in outcomes.items() if str(o).startswith("LỖI LẠ")])
        self.assertEqual(sorted(outcomes["range rất lớn"]), list(range(8)))
        self.assertEqual(outcomes["so bằng số rất lớn"], [])
        self.assertEqual(outcomes["in số rất lớn"], [3])


def _nest(n, wrap):
    f = {"g": 3}
    for _ in range(n):
        f = wrap(f)
    return f


class Values(Base):
    def test_unicode_labels_survive_reopen_and_filters(self):
        odd = ["é", "e\u0301", "😀", "a\x00b", "a", " a ", "İ", "i", "x" * 256, "'; drop table labels;--", "\n"]
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                db = self.open(name, gpu, budget)
                col = db.create("t", "c", 16, COLUMNS, scale=SCALE)
                v = clustered(np.random.default_rng(1), len(odd), 16)
                col.upsert(list(range(len(odd))), v, [{"lang": s, "tags": [s]} for s in odd])
                for reopened in (False, True):
                    if reopened:
                        db.close()
                        db = self.open(name, gpu, budget)
                        col = db.get("t", "c")
                    for i, s in enumerate(odd):
                        self.assertEqual(ids_of(col.search(v[0], 50, {"lang": s})), [i], f"{reopened} lang {s!r}")
                        self.assertEqual(ids_of(col.search(v[0], 50, {"tags": s})), [i], f"{reopened} tags {s!r}")

    def test_rejected_label_leaves_collection_usable(self):
        """Nhãn bị từ chối (surrogate lẻ, quá dài, rỗng) không được làm hỏng bộ sưu tập."""
        db = self.open("bad")
        col = db.create("t", "c", 8, COLUMNS, scale=SCALE)
        v = np.eye(8, dtype=np.float32)
        col.upsert([0], v[:1], [{"lang": "vi"}])
        for label, bad in (("surrogate lẻ", "\ud800"), ("dài 257", "x" * 257), ("rỗng", "")):
            try:
                col.upsert([1, 2], v[1:3], [{"lang": "mới-" + label}, {"lang": bad}])
                print(f"    [nhãn] {label}: được nhận")
            except BadRequest as e:
                print(f"    [nhãn] {label}: BadRequest {e}"[:120])
            except Exception as e:
                self.fail(f"nhãn {label}: {type(e).__name__}: {e}")
            col.upsert([3], v[3:4], [{"lang": "sau-" + label}])
            self.assertEqual(ids_of(col.search(v[0], 9, {"lang": "sau-" + label})), [3], label)
        col.upsert([4], v[4:5], [{"lang": "cuối"}])
        db.close()
        col = self.open("bad").get("t", "c")
        self.assertEqual(ids_of(col.search(v[4], 9, {"lang": "cuối"})), [4])
        self.assertEqual(ids_of(col.search(v[0], 9, {"lang": "vi"})), [0])

    def test_boundary_ids_and_exclude(self):
        edge = [-2 ** 63, -2 ** 63 + 1, -1, 0, 1, 2 ** 32, 2 ** 53 + 1, 2 ** 63 - 1]
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                col = self.open(name, gpu, budget).create("t", "c", 8, ["g"], scale=SCALE, ttl=True)
                v = np.tile(np.eye(8, dtype=np.float32)[:1], (len(edge), 1))     # toàn hoà điểm: thứ tự theo id
                col.upsert(edge, v)
                self.assertEqual(ids_of(col.search(v[0], 100)), edge)
                self.assertEqual(ids_of(col.search(v[0], 100, exclude_ids=edge[::2])), edge[1::2])
                self.assertEqual(ids_of(col.search(v[0], 100, exclude_ids=set(edge[1:]))), edge[:1])
                got = col.add_if_new([5], v[:1], 0.5)
                self.assertEqual(got["duplicates"], {5: edge[0]})
                for bad in (2 ** 63, -2 ** 63 - 1):
                    with self.assertRaises((BadRequest, OverflowError, ValueError)):
                        col.search(v[0], 5, exclude_ids=[bad])
                    with self.assertRaises(BadRequest):
                        col.upsert([bad], v[:1])

    def test_full_columns(self):
        cols = [{"name": "tags", "type": "tags", "max": 32}] + [f"c{i}" for i in range(27)]
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                col = self.open(name, gpu, budget).create("t", "c", 8, cols, scale=SCALE, ttl=True)
                v = np.eye(8, dtype=np.float32)
                full = [f"n{i}" for i in range(32)]
                col.upsert([1, 2], v[:2], [{"tags": full, "c26": 7}, {"tags": full[:31]}])
                self.assertEqual(ids_of(col.search(v[0], 9, {"tags": {"all": full}})), [1])
                self.assertEqual(ids_of(col.search(v[0], 9, {"tags": "n31", "c26": 7})), [1])
                self.assertEqual(ids_of(col.search(v[0], 9, {"tags": {"not": "n31"}})), [2])
                with self.assertRaises(BadRequest):
                    col.upsert([3], v[2:3], [{"tags": full + ["x"]}])


class Live(Base):
    def test_expiry_exactly_at_boundary_and_purge(self):
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                col = self.open(name, gpu, budget, segment_rows=50).create("t", "c", 8, ["g"], scale=SCALE, ttl=True)
                v = np.tile(np.eye(8, dtype=np.float32)[:1], (200, 1))
                t0 = 1_800_000_000.0
                with mock.patch.object(type(col), "_now", lambda self: t0):
                    col.upsert(list(range(200)), v, ttl_s=[10 + (i % 2) * 10 for i in range(200)])
                seen = {}
                for dt in (0, 9, 10, 11, 19, 20, 21):
                    with mock.patch.object(type(col), "_now", lambda self: t0 + dt):
                        seen[dt] = len(col.search(v[0], 1000))
                self.assertEqual(seen, {0: 200, 9: 200, 10: 100, 11: 100, 19: 100, 20: 0, 21: 0})
                with mock.patch.object(type(col), "_now", lambda self: t0 + 11):
                    col.purge_expired()
                    self.assertEqual(col.info()["rows"], 100)
                    self.assertEqual(ids_of(col.search(v[0], 1000)), list(range(1, 200, 2)))
                    self.assertEqual(col.add_if_new([0], v[:1], 0.5)["duplicates"], {0: 1})
                with mock.patch.object(type(col), "_now", lambda self: t0 + 100):
                    self.assertEqual(col.add_if_new([1], v[:1], 0.5, ttl_s=5)["added"], [1])
                    self.assertEqual(ids_of(col.search(v[0], 1000)), [1])

    def test_overwrite_and_purge_during_search(self):
        """Người ghi đổi vai liên tục; mỗi câu trả lời phải là một trạng thái trọn vẹn (đủ 500 hàng, một phiên bản)."""
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                col = self.open(name, gpu, budget, segment_rows=128).create(
                    "t", "c", 8, COLUMNS, scale=SCALE, ttl=True)
                ids = list(range(500))
                v = clustered(np.random.default_rng(2), 500, 8)

                def put(version):
                    col.upsert(ids, v, [{"g": version % 2, "lang": f"v{version}", "tags": [f"v{version % 3}"]}
                                        for _ in ids], ttl_s=3600)

                put(0)
                stop, errors = threading.Event(), []

                def writer():
                    n = 1
                    try:
                        while not stop.is_set():
                            put(n)
                            if n % 3 == 0:
                                col.compact()
                            col.purge_expired()
                            n += 1
                    except Exception as e:
                        errors.append(f"ghi: {e!r}")

                t = threading.Thread(target=writer)
                t.start()
                try:
                    end = time.time() + 4
                    count = 0
                    while time.time() < end and not errors:
                        for flt in (None, {"$or": [{"g": 0}, {"g": 1}]}, {"lang": {"not": "zz"}}):
                            got = ids_of(col.search(v[count % 500], 1000, flt))
                            if sorted(got) != ids:
                                errors.append(f"{flt}: {len(got)} hàng, {len(set(got))} id khác nhau")
                        both = col.search(v[0], 1000, {"g": 0})
                        if len(both) not in (0, 500):
                            errors.append(f"trộn phiên bản: {len(both)}")
                        count += 1
                finally:
                    stop.set()
                    t.join()
                self.assertEqual(errors[:5], [])


def program_source(body, params="sim: f32, g: i32"):
    return f"def score({params}) -> f32:\n" + "".join(f"    {line}\n" for line in body.split("\n"))


class Programs(Base):
    def test_many_distinct_programs_in_one_pass(self):
        """60 chương trình khác nhau, nhiều hơn số giữ sẵn trên card (32), hỏi cùng lúc trên nhiều đoạn."""
        rng = np.random.default_rng(4)
        v, c = clustered(rng, 3000), rows(rng, 3000)
        queries = clustered(rng, 60)
        results = {}
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                col = self.open(name, gpu, budget, segment_rows=256).create("t", "c", DIM, COLUMNS, scale=SCALE)
                col.upsert(list(range(3000)), v, c)
                for i in range(60):
                    extra = "".join(f"    sim = sim + {j}.0 - {j}.0\n" for j in range(i % 13))
                    col.set_program(f"p{i}", "def score(sim: f32, g: i32) -> f32:\n" + extra +
                                    f"    return sim + f32(g) * {i}.0\n")
                out, errors = [None] * 240, []

                def ask(j):
                    i = j % 60
                    flt = None if i % 3 == 0 else {"$or": [{"g": i % 6}] * (1 + i % 7) + [{"tags": "a"}]}
                    try:
                        out[j] = pairs(col.search(queries[i], 7, flt, program=f"p{i}"))
                    except Exception as e:
                        errors.append(f"p{i}: {e!r}")

                for _ in range(3):
                    threads = [threading.Thread(target=ask, args=(j,)) for j in range(240)]
                    with col.lock:
                        for t in threads:
                            t.start()
                        time.sleep(0.2)
                    for t in threads:
                        t.join()
                    self.assertEqual(errors[:3], [])
                    self.assertEqual(out[:60], out[60:120])
                    results.setdefault(name, out[:60])
                    self.assertEqual(out[:60], results[name])
        for name, got in results.items():
            self.assertEqual(got, results["cpu"], name)

    def test_loop_budget_boundary_is_same_in_every_mode(self):
        outcomes = {}
        for name, gpu, budget in MODES:
            col = self.open(name, gpu, budget).create("t", "c", 8, ["g"], scale=SCALE)
            v = clustered(np.random.default_rng(1), 100, 8)
            col.upsert(list(range(100)), v)
            out = []
            for n in (9_000, 9_999, 10_000, 10_001, 20_000):
                col.set_program("l", program_source(
                    "i = 0\nwhile i < n:\n    i = i + 1\nreturn sim + f32(i)", "sim: f32, n: i32"))
                try:
                    out.append((n, ids_of(col.search(v[0], 3, program="l", args={"n": n}))))
                except BadRequest as e:
                    out.append((n, f"BadRequest {str(e)[:60]}"))
            outcomes[name] = out
        print("    [ngân sách]", outcomes["cpu"])
        for name, out in outcomes.items():
            self.assertEqual([(n, o if isinstance(o, list) else "lỗi") for n, o in out],
                             [(n, o if isinstance(o, list) else "lỗi") for n, o in outcomes["cpu"]], name)

    def test_nan_inf_negative_zero_scores(self):
        inf = np.float32(np.inf)
        body = ("if g == 0:\n    return SKIP\nif g == 1:\n    return 1e38 * 1e38\nif g == 2:\n"
                "    return -1e38 * 1e38\nif g == 3:\n    return -0.0\nif g == 4:\n    return 0.0\n"
                "if g == 5:\n    return sqrt(-1.0) * -1.0\nreturn sim")

        def fn(sim, row):
            return {0: np.float32(np.nan), 1: inf, 2: -inf, 3: np.float32(-0.0), 4: np.float32(0.0),
                    5: np.float32(np.nan)}.get(row["g"], sim)

        rng = np.random.default_rng(6)
        v = clustered(rng, 700)
        c = [{"g": i % 7} for i in range(700)]
        oracle = Oracle(["g"], SCALE)
        oracle.upsert(list(range(700)), v, c)
        results = {}
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                col = self.open(name, gpu, budget, segment_rows=100).create("t", "c", DIM, ["g"], scale=SCALE)
                col.upsert(list(range(700)), v, c)
                col.set_program("s", program_source(body))
                got = []
                for kw in ({}, dict(min_score=0.0), dict(min_score=1e300), dict(group_by="g"),
                           dict(diversity=0.5), dict(diversity=1.0)):
                    for k in (1, 150, 450, 1000):
                        for refine in (True, False):
                            hits = col.search(v[0], k, None, refine, program="s", **kw)
                            got.append(pairs(hits))
                            # oracle.py tính 0 * inf = NaN ở diversity=1 nên ca đó chỉ so giữa các chế độ
                            if kw.get("diversity") == 1.0:
                                continue
                            want = oracle.search(v[0], k, None, refine, program=fn, **kw)
                            self.assertEqual(ids_of(hits), [w[0] for w in want], f"{kw} k={k} refine={refine}")
                results[name] = got
        for name, got in results.items():
            self.assertEqual(got, results["cpu"], name)

    def test_source_forms(self):
        col = self.open("src").create("t", "c", 8, ["g", "t", "cols", "row"], scale=SCALE)
        v = np.eye(8, dtype=np.float32)
        col.upsert([1, 2], v[:2], [{"g": 1, "t": 5, "cols": 1, "row": 2}, {"g": 2, "t": 1, "cols": 9, "row": 3}])
        sources = {
            "SKIP + CRLF + chữ Việt": "def s(sim: f32, g: i32) -> f32:\r\n    # chú thích\r\n    if g == 2:\r\n"
                                      "        return SKIP\r\n    return sim\r\n",
            "SKIP + CR đơn": "def s(sim: f32, g: i32) -> f32:\r    if g == 2:\r        return SKIP\r    return sim\r",
            "SKIP + docstring nhiều dòng": 'def s(sim: f32, g: i32) -> f32:\n    """điểm\n    """\n    if g == 2: return SKIP\n    return sim\n',
            "tên cột t/cols/row": "def s(sim: f32, t: i32, cols: i32, row: i32) -> f32:\n    return f32(t+cols+row)\n",
            "hàm tên row": "def row(a: f32) -> f32:\n    return a\ndef s(sim: f32) -> f32:\n    return row(sim)\n",
            "hàm tên t": "def t(a: f32) -> f32:\n    return a\ndef s(sim: f32) -> f32:\n    return t(sim)\n",
            "tham số tên p0/x/sc": "def s(sim: f32, p0: f32, x: i32, sc: f32) -> f32:\n    return sim+p0+sc+f32(x)\n",
            "đệ quy": "def s(sim: f32) -> f32:\n    return s(sim)\n",
            "gọi lạ": "def s(sim: f32) -> f32:\n    return open(1)\n",
            "import": "import os\ndef s(sim: f32) -> f32:\n    return sim\n",
            "kernel": "@kernel\ndef s(sim: f32) -> f32:\n    return sim\n",
            "không trả": "def s(sim: f32) -> f32:\n    sim = sim\n",
        }
        args = {"tham số tên p0/x/sc": dict(p0=1.0, x=2, sc=3.0)}
        odd = []
        for label, source in sources.items():
            try:
                col.set_program("s", source)
                out = ids_of(col.search(v[0], 5, program="s", args=args.get(label)))
            except BadRequest as e:
                out = f"BadRequest: {e}"[:110]
            except Exception as e:
                out = f"LỖI LẠ {type(e).__name__}: {e}"[:160]
                odd.append(label)
            print(f"    [mã] {label}: {out!r}")
        self.assertEqual(odd, [])


class AddIfNew(Base):
    def check_like_one_by_one(self, gpu, name, batch_cols, vecs, min_score, **kw):
        out = {}
        for how in ("lô", "từng hàng"):
            col = self.open(f"{name}-{how}", gpu).create("t", "c", 8, COLUMNS, scale=SCALE)
            col.upsert([1000], -np.ones((1, 8), np.float32))
            n = len(batch_cols)
            if how == "lô":
                got = col.add_if_new(list(range(n)), vecs, min_score, batch_cols, **kw)
                out[how] = (got["added"], got["duplicates"])
            else:
                added, dup = [], {}
                for i in range(n):
                    got = col.add_if_new([i], vecs[i:i + 1], min_score, batch_cols[i:i + 1], **kw)
                    added += got["added"]
                    dup.update(got["duplicates"])
                out[how] = (added, dup)
        self.assertEqual(out["lô"], out["từng hàng"])

    def test_batch_equals_one_by_one_with_filter_on_a_new_label(self):
        v = np.tile(np.eye(8, dtype=np.float32)[:1], (2, 1))
        self.check_like_one_by_one(None, "new", [{"lang": "mới"}] * 2, v, 0.9, flt={"lang": "mới"})

    def test_batch_equals_one_by_one_with_same_on_a_new_label(self):
        v = np.tile(np.eye(8, dtype=np.float32)[:1], (3, 1))
        self.check_like_one_by_one(None, "same", [{"lang": "a"}, {"lang": "a"}, {"lang": "b"}], v, 0.9,
                                   same=["lang"])

    def test_batch_equals_one_by_one_with_filter_on_a_new_tag(self):
        v = np.tile(np.eye(8, dtype=np.float32)[:1], (2, 1))
        self.check_like_one_by_one(None, "tag", [{"tags": ["mới"]}] * 2, v, 0.9, flt={"tags": "mới"})

    def test_batch_equals_one_by_one_with_not_filter_on_a_new_label(self):
        v = np.tile(np.eye(8, dtype=np.float32)[:1], (2, 1))
        self.check_like_one_by_one(None, "not", [{"lang": "mới"}] * 2, v, 0.9, flt={"lang": {"not": "mới"}})

    def test_concurrent_writers_never_both_add(self):
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                col = self.open(name, gpu, budget).create("t", "c", 16, ["g"], scale=SCALE)
                v = clustered(np.random.default_rng(9), 20, 16, centers=1000)
                added = []

                def work(base):
                    for i in range(20):
                        added.extend(col.add_if_new([base * 100 + i], v[i:i + 1], 8.0)["added"])

                col.upsert([999999], -v[:1])
                threads = [threading.Thread(target=work, args=(b,)) for b in range(8)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertEqual(sorted(a % 100 for a in added), sorted(set(a % 100 for a in added)))


OLD_WRITER = """
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from synvec import Database
import synvec
assert synvec.__file__.startswith(sys.argv[1]), synvec.__file__
db = Database(sys.argv[2], gpu=None, segment_rows=300, snapshot_every_s=0)
col = db.create("t", "c", 16, ["g", "y"], scale=3.0)
rng = np.random.default_rng(1)
v = rng.standard_normal((1000, 16)).astype(np.float32)
col.upsert(list(range(1000)), v, [{"g": i % 7, "y": 2000 + i % 25} for i in range(1000)], [f"văn bản {i}" for i in range(1000)])
col.delete(list(range(0, 1000, 9)))
if sys.argv[3] == "snap":
    col.snapshot()
col.upsert(list(range(2000, 2100)), v[:100])
np.save(sys.argv[2] + "/q.npy", v[:5])
import json
json.dump([[[h["id"], h["score"]] for h in col.search(q, 20, f)] for q in v[:5] for f in (None, {"g": 3}, {"y": [2001, 2004]})],
          open(sys.argv[2] + "/answers.json", "w"))
db.close()
"""


class OldData(Base):
    def test_folder_written_by_previous_commit_opens_and_answers_the_same(self):
        old = self.tmp / "old_code"
        archive = subprocess.run(["git", "-C", str(ROOT), "archive", "HEAD", "synvec"], capture_output=True, check=True)
        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
            tar.extractall(old, filter="data")
        env = dict(os.environ, SYNBIT_ROOT=os.environ.get("SYNBIT_ROOT", str(ROOT.parent / "SynBit")),
                   PYTHONIOENCODING="utf-8")
        for how in ("log", "snap"):
            data = self.tmp / how
            data.mkdir()
            done = subprocess.run([sys.executable, "-c", OLD_WRITER, str(old), str(data), how], env=env,
                                  capture_output=True, text=True, encoding="utf-8", cwd=self.tmp)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            want = json.loads((data / "answers.json").read_text())
            q = np.load(data / "q.npy")
            for name, gpu, budget in MODES:
                with self.subTest(how=how, mode=name):
                    db = self.open(how, gpu, budget, segment_rows=300)
                    col = db.get("t", "c")
                    got = [[[h["id"], h["score"]] for h in col.search(x, 20, f)]
                           for x in q for f in (None, {"g": 3}, {"y": [2001, 2004]})]
                    self.assertEqual(got, want)
                    self.assertEqual(col.texts([1])[1], "văn bản 1")
                    db.close()


class Network(Base):
    def setUp(self):
        super().setUp()
        self.servers, self.clients = [], []

    def tearDown(self):                               # tắt máy chủ trước khi xoá thư mục
        for c in self.clients:
            c.close()
        for s in self.servers:
            s.stop()
        super().tearDown()

    def serve(self, **extra):
        cfg = dict(host="127.0.0.1", port=0, gpu=GPU, segment_rows=500, snapshot_every_s=0, **extra)
        server = Server(cfg)
        self.servers.append(server)
        return server

    def client(self, server, key):
        c = Client(server.url, key)
        self.clients.append(c)
        return c

    def wait(self, follower, a, name):
        end = time.time() + 30
        while time.time() < end:
            state = follower.followers[0].state.get(name)
            if state and state["seq"] == a.info(name)["seq"]:
                time.sleep(0.2)
                return
            time.sleep(0.05)
        self.fail(f"bản sao không bắt kịp: {follower.followers[0].state}")

    def test_replica_gets_labels_tags_ttl_programs_and_restarts(self):
        leader = self.serve(root=str(self.tmp / "leader"), tenants=tenants(KEYS))
        a = self.client(leader, "a_admin")
        rng = np.random.default_rng(3)
        v = clustered(rng, 1500, 16)
        a.create("rep", 16, COLUMNS, ttl=True)
        c = rows(rng, 1500)
        a.upsert("rep", range(1500), v, {n: [r.get(n) for r in c] for n in ("g", "lang", "tags")}, ttl_s=3600)
        follow = dict(leader=leader.url, key="a_repl", tenant="a", collections=["rep"], interval_s=0.05, page=200)
        cfg = dict(root=str(self.tmp / "follower"), tenants=tenants({"f_admin": ("a", "admin")}), follow=[follow])
        f = self.serve(**cfg)
        fc = self.client(f, "f_admin")
        self.wait(f, a, "rep")
        filters = [None, {"lang": "vi"}, {"tags": {"all": ["a", "b"]}}, {"$or": [{"lang": "en"}, {"tags": "c"}]}]

        def same(what):
            for flt in filters:
                self.assertEqual(fc.search_many("rep", v[:4], 9, flt), a.search_many("rep", v[:4], 9, flt),
                                 f"{what} {flt}")

        same("chép lần đầu")
        a.upsert("rep", range(1400, 1600), v[:200], {"lang": ["ru"] * 200, "tags": [["mới", "a"]] * 200}, ttl_s=3600)
        a.set_program("rep", "p", "def s(sim: f32, lang: i32, muon: i32) -> f32:\n"
                                  "    if lang == muon:\n        return sim + 100.0\n    return sim\n")
        self.wait(f, a, "rep")
        filters += [{"lang": "ru"}, {"tags": "mới"}]
        same("sau nhãn mới")
        end = time.time() + 10
        while time.time() < end and "p" not in fc.programs("rep"):
            time.sleep(0.05)
        self.assertEqual(fc.search("rep", v[0], 5, program="p", args={"muon": "ru"}),
                         a.search("rep", v[0], 5, program="p", args={"muon": "ru"}))
        a.drop_program("rep", "p")
        end = time.time() + 10
        while time.time() < end and "p" in fc.programs("rep"):
            time.sleep(0.05)
        self.assertNotIn("p", fc.programs("rep"))
        f.stop()
        f = self.serve(**cfg)
        fc = self.client(f, "f_admin")
        a.upsert("rep", [9000], v[:1], {"lang": ["sau-khi-tắt"]})
        self.wait(f, a, "rep")
        filters.append({"lang": "sau-khi-tắt"})
        same("sau khởi động lại")

    def test_http_options_and_bad_bodies(self):
        leader = self.serve(root=str(self.tmp / "h"), tenants=tenants(KEYS))
        a = self.client(leader, "a_admin")
        v = np.tile(np.eye(8, dtype=np.float32)[:1], (6, 1))
        a.create("m", 8, ["g", {"name": "lang", "type": "text"}], ttl=True)
        a.upsert("m", range(6), v, {"g": [0, 0, 1, 1, 2, 2], "lang": list("aabbcc")}, ttl_s=3600)
        self.assertEqual(ids_of(a.search("m", v[0], 10, exclude_ids={0, 1})), [2, 3, 4, 5])
        self.assertEqual(ids_of(a.search("m", v[0], 10, group_by="lang")), [0, 2, 4])
        self.assertEqual(ids_of(a.search("m", v[0], 10, min_score=1e9)), [])
        a.set_program("m", "inf", "def s(sim: f32) -> f32:\n    return 1e38 * 1e38\n")
        status, raw = self.raw(leader, "/v1/collections/m/search",
                               json.dumps(dict(vector=v[0].tolist(), k=2, program="inf")))
        print(f"    [http] điểm vô cực: {status} {raw[:160]}")
        strict = not (status == 200 and "Infinity" in raw)
        bad = {
            "k chuỗi": dict(k="5"), "k âm": dict(k=-1), "k khổng lồ": dict(k=10 ** 30),
            "min_score chuỗi": dict(min_score="1"), "min_score NaN": dict(min_score=float("nan")),
            "diversity 2": dict(diversity=2), "group_by lạ": dict(group_by="zz"),
            "exclude_ids số": dict(exclude_ids=5), "exclude_ids chữ": dict(exclude_ids=["x"]),
            "program lạ": dict(program="zz"), "program là số": dict(program=5), "args không program": dict(args={"a": 1}),
            "filter list": dict(filter=[1]), "filter sâu": dict(filter=_nest(900, lambda f: {"$not": f})),
        }
        failures = []
        for label, extra in bad.items():
            status, raw = self.raw(leader, "/v1/collections/m/search",
                                   json.dumps({"vector": v[0].tolist(), "k": 3, **extra}))
            print(f"    [http] {label}: {status} {raw[:110]}")
            if status >= 500:
                failures.append((label, status))
        for label, path, body in (
                ("ttl_s âm", "upsert", dict(ids=[7], vectors=v[:1].tolist(), ttl_s=-1)),
                ("ttl_s chuỗi", "upsert", dict(ids=[7], vectors=v[:1].tolist(), ttl_s="5")),
                ("rows thiếu id", "add_if_new", dict(rows=[{"vector": v[0].tolist()}], min_score=1)),
                ("same không phải list", "add_if_new",
                 dict(ids=[7], vectors=v[:1].tolist(), min_score=1, same="lang")),
                ("thiếu min_score", "add_if_new", dict(ids=[7], vectors=v[:1].tolist())),
                ("lô rỗng", "add_if_new", dict(ids=[], vectors=[], min_score=1)),
                ("set_program rỗng", "set_program", dict(name="x", source="")),
                ("set_program dài", "set_program", dict(name="x", source="#" * 30_000)),
                ("set_program ngoặc sâu", "set_program",
                 dict(name="x", source="def s(sim: f32) -> f32:\n    return " + "(" * 5000 + "sim" + ")" * 5000)),
                ("set_program cộng dài", "set_program",
                 dict(name="x", source="def s(sim: f32) -> f32:\n    return " + "sim+" * 4000 + "sim")),
                ("drop_program lạ", "drop_program", dict(name=[1]))):
            status, raw = self.raw(leader, f"/v1/collections/m/{path}", json.dumps(body))
            print(f"    [http] {label}: {status} {raw[:110]}")
            if status >= 500:
                failures.append((label, status))
        self.assertEqual(failures, [])
        self.assertTrue(strict, "trả lời có Infinity: không phải JSON chuẩn")

    def raw(self, server, path, body):
        import http.client
        conn = http.client.HTTPConnection(*server.httpd.server_address[:2], timeout=60)
        try:
            conn.request("POST", path, body=body.encode(), headers={"Authorization": "Bearer a_admin"})
            r = conn.getresponse()
            return r.status, r.read().decode()
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
