"""Hai câu hỏi còn lại: (1) 64 triệu hàng có chạy được không, (2) ghi liên tục thì sao.

(1) GROUP BY / JOIN / ORDER BY ở 16 và 64 triệu hàng: SynBit (cột sẵn trên card) và DuckDB.
    Đo luôn thời gian nạp cột lên card và bộ nhớ card dùng (nvidia-smi).
(2) Ghi liên tục: cột chính nằm trên card, bản ghi mới gom ở máy (delta). Truy vấn GROUP BY =
    tính phần chính trên card + phần delta bằng NumPy rồi gộp. So với hai cách đơn giản:
    nạp lại cả cột sau mỗi đợt ghi, và DuckDB (chèn đợt mới rồi truy vấn).

    python write_and_scale.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import numpy as np

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent))
import synvec_paths  # noqa: E402,F401
from synbit import tables
from synbit.blocks import put
from sql_vs_synbit import make_data, median_ms, read, syn_group, syn_join, syn_sort

HERE = Path(__file__).resolve().parent


def vram_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()[0]
    return int(out)


def merge_groups(main, delta):
    """Gộp hai bảng nhóm (key, count, add, max) theo khoá."""
    key = np.concatenate([main[:, 0], delta[:, 0]])
    order = np.argsort(key, kind="stable")
    key = key[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    cols = [np.concatenate([main[:, i], delta[:, i]])[order] for i in (1, 2, 3)]
    return np.stack([key[starts], np.add.reduceat(cols[0], starts),
                     np.add.reduceat(cols[1], starts), np.maximum.reduceat(cols[2], starts)], axis=1)


def delta_group(customer_id, amount):
    order = np.argsort(customer_id, kind="stable")
    key = customer_id[order]
    amt = amount[order].astype(np.int64)
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    count = np.diff(np.r_[starts, key.size])
    return np.stack([key[starts], count, np.add.reduceat(amt, starts),
                     np.maximum.reduceat(amt, starts)], axis=1).astype(np.int64)


def scale(n, repeats):
    orders, customers = make_data(n)
    row = {"n": n}
    con = duckdb.connect()
    con.register("o_np", {"id": np.arange(n, dtype=np.int32), **orders})
    con.register("c_np", customers)
    con.execute("CREATE TABLE orders AS SELECT * FROM o_np")
    con.execute("CREATE TABLE customers AS SELECT * FROM c_np")
    duck = {
        "group": lambda: np.array(con.execute(
            "SELECT customer_id, COUNT(*), SUM(amount), MAX(amount) FROM orders "
            "GROUP BY customer_id ORDER BY customer_id").fetchall(), dtype=np.int64),
        "join": lambda: con.execute("SELECT COUNT(*), SUM(c.region) FROM orders o "
                                    "JOIN customers c ON c.id = o.customer_id").fetchone(),
        "sort": lambda: con.execute("SELECT id FROM orders ORDER BY score, id").fetchnumpy()["id"]}
    for q, call in duck.items():
        row[f"duck_{q}"] = median_ms(call, repeats)
    expected = {q: call() for q, call in duck.items()}
    del con

    before = vram_mib()
    start = time.perf_counter()
    cid = put(orders["customer_id"]); amt = put(orders["amount"]); score = put(orders["score"])
    cust = put(customers["id"]); region = put(customers["region"])
    row["upload_ms"] = round((time.perf_counter() - start) * 1e3, 1)
    o = {"customer_id": cid, "amount": amt, "score": score}
    c = {"id": cust, "region": region}
    try:
        assert np.array_equal(syn_group(o, "gpu"), expected["group"]), "GROUP BY sai"
        assert syn_join(o, c, "gpu") == tuple(expected["join"]), "JOIN sai"
        assert np.array_equal(syn_sort(o, "gpu").astype(np.int32), expected["sort"]), "ORDER BY sai"
        row["synbit_group"] = median_ms(lambda: syn_group(o, "gpu"), repeats)
        row["synbit_join"] = median_ms(lambda: syn_join(o, c, "gpu"), repeats)
        row["synbit_sort"] = median_ms(lambda: syn_sort(o, "gpu"), repeats)
        row["vram_mib_columns_and_peak"] = vram_mib() - before
        row["ok"] = True
    except Exception as error:                      # hết bộ nhớ card, v.v.: ghi lại, không dừng
        row["ok"] = False
        row["error"] = repr(error)[:300]
    for x in (cid, amt, score, cust, region):
        x.free()
    return row


def writes(n, repeats):
    """Ghi liên tục trên n hàng: truy vấn GROUP BY sau mỗi đợt ghi."""
    orders, customers = make_data(n)
    rng = np.random.default_rng(7)
    m = customers["id"].size
    result = {"n": n, "batches": []}
    con = duckdb.connect()
    con.register("o_np", {"id": np.arange(n, dtype=np.int32), **{k: orders[k] for k in orders}})
    con.execute("CREATE TABLE orders AS SELECT * FROM o_np")
    group_sql = ("SELECT customer_id, COUNT(*), SUM(amount), MAX(amount) FROM orders "
                 "GROUP BY customer_id ORDER BY customer_id")
    cid, amt = put(orders["customer_id"]), put(orders["amount"])
    main = syn_group({"customer_id": cid, "amount": amt}, "gpu")
    result["resident_group_ms"] = median_ms(
        lambda: syn_group({"customer_id": cid, "amount": amt}, "gpu"), repeats)
    result["reupload_ms"] = median_ms(lambda: (put(orders["customer_id"]).free(),
                                                put(orders["amount"]).free()), repeats)
    for batch in (1_000, 10_000, 100_000, 1_000_000):
        dc = rng.integers(0, m, batch, dtype=np.int32)
        da = rng.integers(0, 1000, batch, dtype=np.int32)
        # đúng đắn: main + delta = tính lại trên toàn bộ
        full_c, full_a = np.concatenate([orders["customer_id"], dc]), np.concatenate([orders["amount"], da])
        merged = merge_groups(main, delta_group(dc, da))
        want = delta_group(full_c, full_a)
        assert np.array_equal(merged, want), "gộp main+delta sai"
        delta_ms = median_ms(lambda: merge_groups(syn_group({"customer_id": cid, "amount": amt}, "gpu"),
                                                  delta_group(dc, da)), repeats)
        # DuckDB: chèn đợt rồi truy vấn (chèn ở bảng phụ để mỗi lượt đo giống nhau)
        con.register("d_np", {"id": n + np.arange(batch, dtype=np.int32), "customer_id": dc,
                              "amount": da, "score": da})
        con.execute("CREATE OR REPLACE TABLE delta AS SELECT * FROM d_np")
        inserts = []
        for _ in range(3):                           # chèn đợt, đo, rồi bỏ đợt đi (ngoài giờ đo)
            start = time.perf_counter()
            con.execute("INSERT INTO orders SELECT * FROM delta")
            inserts.append((time.perf_counter() - start) * 1e3)
            con.execute("DELETE FROM orders WHERE id >= ?", [n])
        con.execute("INSERT INTO orders SELECT * FROM delta")          # truy vấn khi đã có đợt mới
        query_ms = median_ms(lambda: con.execute(group_sql).fetchall(), repeats)
        con.execute("DELETE FROM orders WHERE id >= ?", [n])
        base_ms = median_ms(lambda: con.execute(group_sql).fetchall(), repeats)
        result["batches"].append({
            "batch": batch, "synbit_main_plus_delta_ms": delta_ms,
            "duck_insert_ms": round(sorted(inserts)[1], 2), "duck_query_after_insert_ms": query_ms,
            "duck_query_without_delta_ms": base_ms})
        print(json.dumps(result["batches"][-1]), flush=True)
    cid.free(); amt.free()
    return result


def main():
    out = {"unit": "ms", "scale": [], "writes": None}
    if "--writes-only" not in sys.argv:
        for n in (16_000_000, 64_000_000):
            row = scale(n, 3)
            out["scale"].append(row)
            print(json.dumps(row), flush=True)
    out["writes"] = writes(16_000_000, 3)
    name = "results_writes.json" if "--writes-only" in sys.argv else "results_write_scale.json"
    (HERE / name).write_text(json.dumps(out, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
