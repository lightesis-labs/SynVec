"""Chương trình điểm chạy trên card: đúng như bản tính độc lập (tests/oracle.py) và giống hệt ở card / chép tạm / CPU;
chương trình sai bị từ chối, chương trình lỗi khi chạy chỉ làm hỏng câu hỏi của chính nó.
"""
import threading
import time
import unittest

import numpy as np

from test_core import DIM, MODES, SCALE, Base, BadRequest, clustered
from test_filters import COLUMNS, rows
from oracle import Oracle

F = np.float32

LINEAR = '''
def score(sim: f32, g: i32, tran: i32, w: f32) -> f32:
    if g > tran:
        return SKIP
    return sim + w * f32(g)
'''


def linear(tran, w):
    return lambda sim, row: F(np.nan) if row["g"] > tran else sim + F(w) * F(row["g"])


DECAY = '''
def decay(age: i32, half: i32) -> f32:
    w = 1.0
    while age >= half:
        w = w * 0.5
        age = age - half
    return w

def score(sim: f32, g: i32, now: i32, half: i32) -> f32:
    return sim * decay(now - g, half)
'''


def decayed(now, half):
    def f(sim, row):
        w, age = F(1.0), now - row["g"]
        while age >= half:
            w, age = w * F(0.5), age - half
        return sim * w
    return f


BOOST = '''
def score(sim: f32, lang: i32, mine: i32, bonus: f32) -> f32:
    """Ưu tiên ngôn ngữ của người hỏi."""
    if lang == mine:
        return sim + bonus
    return sim
'''


def boost(mine, bonus):
    return lambda sim, row: sim + F(bonus) if row["lang"] == mine else sim


# (mã, args, hàm độc lập)
CASES = [
    (LINEAR, dict(tran=3, w=0.5), linear(3, 0.5)),
    (LINEAR, dict(tran=0, w=-2.0), linear(0, -2.0)),
    (LINEAR, dict(tran=-1, w=1.0), linear(-1, 1.0)),                 # loại hết
    (LINEAR, dict(tran=9, w=1000.0), linear(9, 1000.0)),             # cột lấn át độ giống: ứng viên khác hẳn
    (DECAY, dict(now=12, half=3), decayed(12, 3)),
    (BOOST, dict(mine="en", bonus=2.5), boost("en", 2.5)),
    (BOOST, dict(mine="chưa-từng-ghi", bonus=50.0), boost("x", 50.0)),
]


def answers(col, queries, filters, ks=(1, 7), refines=(True, False), **kw):
    out = []
    for name_args in range(len(CASES)):
        _, args, _ = CASES[name_args]
        for q in queries:
            for f in filters:
                for k in ks:
                    for r in refines:
                        out.append([(h["id"], h["score"], h["similarity"])
                                    for h in col.search(q, k, f, r, program=f"p{name_args}", args=args, **kw)])
    return out


def expected(oracle, queries, filters, ks=(1, 7), refines=(True, False), **kw):
    out = []
    for _, _, fn in CASES:
        for q in queries:
            for f in filters:
                for k in ks:
                    for r in refines:
                        out.append(oracle.search(q, k, f, r, program=fn, **kw))
    return out


class Programs(Base):
    def setup_col(self, name, gpu=None, budget=None, n=2000, scale=SCALE, **options):
        rng = np.random.default_rng(5)
        v, c, queries = clustered(rng, n), rows(rng, n), clustered(rng, 3)
        db = self.open(name, gpu, budget, **options)
        col = db.create("t", "c", DIM, COLUMNS, scale=scale)
        col.upsert(list(range(n)), v, c)
        oracle = Oracle(COLUMNS, scale)
        oracle.upsert(list(range(n)), v, c)
        for i, (source, _, _) in enumerate(CASES):
            col.set_program(f"p{i}", source)
        return db, col, oracle, v, queries

    def assertHits(self, got, want):
        self.assertEqual([[h[0] for h in g] for g in got], [[h[0] for h in w] for w in want])
        for g, w in zip(got, want):
            if g:
                np.testing.assert_allclose([h[1:] for h in g], [h[1:] for h in w], rtol=1e-6, atol=1e-6)


class TestPrograms(Programs):
    def test_matches_oracle_in_every_mode(self):
        filters = [None, {"tags": "a"}, {"$or": [{"g": [0, 1]}, {"lang": "fr"}]}]
        for scale in (SCALE, 60.0):                       # thang 60: mã rất thô, nhiều hoà điểm, phải nới c
            results = {}
            for name, gpu, budget in MODES:
                with self.subTest(mode=name, scale=scale):
                    _, col, oracle, _, queries = self.setup_col(f"{name}{int(scale)}", gpu, budget, scale=scale)
                    results[name] = answers(col, queries, filters)
                    self.assertHits(results[name], expected(oracle, queries, filters))
            self.assertTrue(all(r == results["cpu"] for r in results.values()))

    def test_exclude_min_score_group_diversity_with_program(self):
        results = {}
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                _, col, oracle, _, queries = self.setup_col(name, gpu, budget)
                got = []
                for kw in (dict(exclude_ids=list(range(0, 2000, 3))), dict(min_score=4.0), dict(group_by="lang"),
                           dict(group_by="g"), dict(diversity=0.5)):
                    with self.subTest(**{k: str(v)[:20] for k, v in kw.items()}):
                        part = answers(col, queries[:2], [None, {"tags": "b"}], **kw)
                        self.assertHits(part, expected(oracle, queries[:2], [None, {"tags": "b"}], **kw))
                        got.append(part)
                results[name] = got
        self.assertTrue(all(r == results["cpu"] for r in results.values()))

    def test_search_many_and_mixed_batch(self):
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                _, col, _, v, _ = self.setup_col(name, gpu, budget, result_cache=0)    # đếm lượt quét, không đệm
                jobs = []
                for i in range(40):
                    case = i % (len(CASES) + 2)
                    kw = dict(program=f"p{case}", args=CASES[case][1]) if case < len(CASES) else \
                        dict(exclude_ids=[i]) if case == len(CASES) else {}
                    jobs.append((v[i], {"tags": "a"} if i % 3 == 0 else None, kw))
                want = [col.search(q, 5, f, **kw) for q, f, kw in jobs]
                got = [None] * len(jobs)

                def one(i):
                    q, f, kw = jobs[i]
                    got[i] = col.search(q, 5, f, **kw)

                scans = col.info()["scans"]
                with col.lock:                               # giữ khoá cho các câu dồn lại thành lượt lớn
                    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(jobs))]
                    for t in threads:
                        t.start()
                    while len(col.combiner.waiting) < len(jobs):
                        time.sleep(0.001)
                for t in threads:
                    t.join()
                self.assertEqual(got, want)
                self.assertLess(col.info()["scans"] - scans, len(jobs))
                many = col.search_many(v[:30], 5, program="p0", args=CASES[0][1])
                self.assertEqual(many, [col.search(q, 5, program="p0", args=CASES[0][1]) for q in v[:30]])

    def test_runtime_fault_only_fails_its_own_question(self):
        bad = {
            "vongLap": "def s(sim: f32, g: i32) -> f32:\n    while g < 100:\n        sim = sim + 1.0\n    return sim\n",
            # chỉ lỗi khi sim lớn: qua được vòng đầu ở hàng thường, lỗi ở hàng giống nhất
            "lech": "def s(sim: f32, g: i32) -> f32:\n    while sim > 2.0:\n        g = g + 1\n    return sim\n",
        }
        for name, gpu, budget in MODES:
            with self.subTest(mode=name):
                _, col, _, v, _ = self.setup_col(name, gpu, budget, n=900, result_cache=0)
                plain = col.search(v[0], 5)
                for key, source in bad.items():
                    col.set_program(key, source)
                    with self.subTest(program=key):
                        with self.assertRaises(BadRequest):
                            col.search(v[0], 5, program=key)
                        self.assertEqual(col.search(v[0], 5), plain)
                        results, errors = [], []

                        def good():
                            results.append(col.search(v[0], 5))

                        def broken():
                            try:
                                col.search(v[0], 5, program=key)
                            except BadRequest as e:
                                errors.append(e)

                        with col.lock:
                            threads = [threading.Thread(target=f) for f in (good, broken, good)]
                            for t in threads:
                                t.start()
                            while len(col.combiner.waiting) < 3:
                                time.sleep(0.001)
                        for t in threads:
                            t.join()
                        self.assertEqual((results, len(errors)), ([plain, plain], 1))
                # chia số nguyên cho 0 cho ra 0 (quy ước của SynBit), không phải lỗi, giống nhau ở mọi nơi
                col.set_program("chia0", "def s(sim: f32, g: i32) -> f32:\n    return sim + f32(g // (g - g))\n")
                self.assertEqual([h["score"] for h in col.search(v[0], 5, program="chia0")],
                                 [float(np.float32(h["score"])) for h in plain])
                col.set_program("ok", LINEAR)
                self.assertTrue(col.search(v[0], 5, program="ok", args=dict(tran=5, w=0.1)))


class TestProgramRegistry(Programs):
    def test_bad_programs_and_arguments(self):
        _, col, _, v, _ = self.setup_col("cpu", n=50)
        for source in ("", "def", "x = 1", "import os\ndef s(sim: f32) -> f32:\n    return sim\n",
                       "def s(sim: i32) -> f32:\n    return 0.0\n", "def s(sim: f32, tags: i32) -> f32:\n    return sim\n",
                       "def s(sim: f32, a: i32s) -> f32:\n    return sim\n", "def s(sim: f32, a) -> f32:\n    return sim\n",
                       "def s(sim: f32) -> i32:\n    return 1\n", "def s(sim: f32) -> f32:\n    return open(sim)\n",
                       "def s(sim: f32) -> f32:\n    return s(sim)\n", "def s(sim: f32) -> f32:\n    SKIP = 1.0\n    return sim\n",
                       "def synvec_row(sim: f32) -> f32:\n    return sim\n", "def s(sim: f32 = 1.0) -> f32:\n    return sim\n",
                       "def s(*sim: f32) -> f32:\n    return 0.0\n", "#" * 30_000):
            with self.subTest(source=source[:60]), self.assertRaises(BadRequest):
                col.set_program("x", source)
        with self.assertRaises(BadRequest):
            col.set_program("tên có dấu cách", LINEAR)
        for kw in (dict(program="khongco"), dict(program=3), dict(program="p0"), dict(program="p0", args={"tran": 1}),
                   dict(program="p0", args={"tran": 1, "w": 1.0, "thua": 2}), dict(program="p0", args=[1, 2]),
                   dict(program="p0", args={"tran": 1.5, "w": 1.0}), dict(program="p0", args={"tran": 2 ** 31, "w": 1.0}),
                   dict(program="p0", args={"tran": 1, "w": "a"}), dict(program="p0", args={"tran": 1, "w": float("nan")}),
                   dict(program="p0", args={"tran": True, "w": 1.0}), dict(args={"tran": 1}),
                   dict(program="p0", args=CASES[0][1], coarse=10)):
            with self.subTest(kw=str(kw)[:80]), self.assertRaises(BadRequest):
                col.search(v[0], 3, **kw)
        with self.assertRaises(KeyError):
            col.drop_program("khongco")

    def test_replace_drop_persist(self):
        db, col, _, v, _ = self.setup_col("cpu", n=300)
        args = dict(tran=5, w=10.0)
        first = col.search(v[0], 5, program="p0", args=args)
        col.set_program("p0", LINEAR.replace("sim + w", "sim - w"))
        second = col.search(v[0], 5, program="p0", args=args)
        self.assertNotEqual(first, second)
        col.drop_program("p1")
        with self.assertRaises(BadRequest):
            col.search(v[0], 5, program="p1", args=args)
        col = self.reopen(db, "cpu").get("t", "c")
        self.assertEqual(col.search(v[0], 5, program="p0", args=args), second)
        self.assertEqual(col.info()["programs"], ["p0"] + [f"p{i}" for i in range(2, len(CASES))])
        self.assertEqual(col.programs()["p0"]["args"], dict(tran="i32", w="f32"))

    def test_register_and_drop_while_searching(self):
        _, col, _, v, _ = self.setup_col("gpu" if len(MODES) > 1 else "cpu", *MODES[min(1, len(MODES) - 1)][1:], n=600)
        args = dict(tran=5, w=0.5)
        want = col.search(v[0], 5, program="p0", args=args)
        stop, errors = threading.Event(), []

        def read():
            try:
                while not stop.is_set():
                    assert col.search(v[0], 5, program="p0", args=args) == want
            except BaseException as e:
                errors.append(e)

        threads = [threading.Thread(target=read) for _ in range(3)]
        for t in threads:
            t.start()
        for i in range(40):                               # hơn MAX_RUNNERS: chương trình cũ bị đẩy khỏi card
            col.set_program(f"q{i}", f"def s(sim: f32) -> f32:\n    return sim + {i}.0\n")
            self.assertAlmostEqual(col.search(v[0], 1, program=f"q{i}")[0]["score"]
                                   - col.search(v[0], 1, program=f"q{i}")[0]["similarity"], i, places=3)
            if i % 2:
                col.drop_program(f"q{i}")
        stop.set()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
