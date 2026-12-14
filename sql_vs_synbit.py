"""Thí nghiệm: truy vấn kiểu SQL (GROUP BY, JOIN, ORDER BY) bằng SQLite so với SynBit trên card.

Cùng một dữ liệu nằm trong SQLite (bộ nhớ). Mỗi truy vấn đo ba cách:
  sqlite     : chính SQLite chạy câu SQL (kết quả đưa về Python)
  resident   : cột đã nằm sẵn trên card (nạp một lần), chỉ tính + đọc kết quả về
  cold       : nạp cột từ SQLite sang NumPy + tính trên card + đọc về (lần đầu, chưa có gì trên card)
Kết quả luôn được đối chiếu với SQLite (sai là dừng).

    cd H:\\SynBit
    python sql_vs_synbit.py [--backend gpu|vulkan]
                                                                    [--repeats 5] [N ...]
"""
import argparse
import itertools
import json
import platform
import sqlite3
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent))
import synvec_paths  # noqa: E402,F401
from synbit import tables
from synbit.blocks import put

HERE = Path(__file__).resolve().parent
SEED = 2026


def make_data(n):
    """orders(id, customer_id, amount, score) và customers(id, region); khoảng n/100 khách."""
    rng = np.random.default_rng(SEED)
    m = max(n // 100, 1)
    orders = {"customer_id": rng.integers(0, m, n, dtype=np.int32),
              "amount": rng.integers(0, 1000, n, dtype=np.int32),
              "score": rng.integers(-2**31, 2**31 - 1, n, dtype=np.int32)}
    customers = {"id": np.arange(m, dtype=np.int32),
                 "region": rng.integers(0, 7, m, dtype=np.int32)}
    return orders, customers


def build_sqlite(orders, customers):
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INT, amount INT, score INT)")
    db.execute("CREATE TABLE customers(id INTEGER PRIMARY KEY, region INT)")
    n = orders["amount"].size
    db.executemany("INSERT INTO orders VALUES (?,?,?,?)",
                   zip(range(n), orders["customer_id"].tolist(), orders["amount"].tolist(),
                       orders["score"].tolist()))
    db.executemany("INSERT INTO customers VALUES (?,?)",
                   zip(customers["id"].tolist(), customers["region"].tolist()))
    db.commit()
    return db


def load_columns(db, table, columns, n):
    """Các cột INT của bảng (theo id) sang NumPy i32: bước 'nạp' của cách cold."""
    cursor = db.execute(f"SELECT {', '.join(columns)} FROM {table} ORDER BY id")
    flat = np.fromiter(itertools.chain.from_iterable(cursor), np.int32, n * len(columns))
    flat = flat.reshape(n, len(columns))
    return {name: np.ascontiguousarray(flat[:, i]) for i, name in enumerate(columns)}


def median_ms(call, repeats):
    call()                                     # lần chạy làm nóng (biên dịch kernel, cấp bộ nhớ)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        times.append((time.perf_counter() - start) * 1e3)
    return round(statistics.median(times), 2)


def read(x):
    return np.asarray(x.get() if hasattr(x, "get") else x)


# ---- ba truy vấn: bản SQLite và bản SynBit -----------------------------------------------------
def sql_group(db):
    rows = db.execute("SELECT customer_id, COUNT(*), SUM(amount), MAX(amount) "
                      "FROM orders GROUP BY customer_id").fetchall()
    return np.array(rows, dtype=np.int64)


def syn_group(cols, backend):
    g = tables.group_by(cols["customer_id"], cols["amount"], ("add", "max"), backend=backend)
    return np.stack([read(g["key"]), read(g["count"]), read(g["add"]), read(g["max"])],
                    axis=1).astype(np.int64)


def sql_join(db):
    return db.execute("SELECT COUNT(*), SUM(c.region) FROM orders o "
                      "JOIN customers c ON c.id = o.customer_id").fetchone()


def syn_join(cols, cust, backend):
    left_rows, right_rows = tables.join(cols["customer_id"], cust["id"], backend=backend)
    region = read(tables.take(cust["region"], right_rows, backend=backend))
    return int(region.size), int(region.astype(np.int64).sum())


def sql_sort(db):
    return np.array([r[0] for r in db.execute("SELECT id FROM orders ORDER BY score, id")],
                    dtype=np.int64)


def syn_sort(cols, backend):
    return read(tables.argsort(cols["score"], backend=backend)).astype(np.int64)


def run(n, backend, repeats):
    orders, customers = make_data(n)
    db = build_sqlite(orders, customers)
    m = customers["id"].size

    expected_group = sql_group(db)
    expected_join = sql_join(db)
    expected_sort = sql_sort(db)

    row = {"n": n, "customers": m}
    row["sqlite_group"] = median_ms(lambda: sql_group(db), repeats)
    row["sqlite_join"] = median_ms(lambda: sql_join(db), repeats)
    row["sqlite_sort"] = median_ms(lambda: sql_sort(db), repeats)

    # cold: nạp đúng các cột truy vấn cần từ SQLite sang NumPy (đo thật), rồi tính
    needs = {"group": (("orders", ["customer_id", "amount"]),),
             "join": (("orders", ["customer_id"]), ("customers", ["id", "region"])),
             "sort": (("orders", ["score"]),)}
    for q, parts in needs.items():
        row[f"load_{q}"] = median_ms(
            lambda parts=parts: [load_columns(db, t, c, n if t == "orders" else m) for t, c in parts],
            repeats)
    host_orders = load_columns(db, "orders", list(orders), n)
    host_customers = load_columns(db, "customers", ["id", "region"], m)

    # resident: cột đã nằm sẵn trên card
    with put(host_orders["customer_id"], backend) as cid, put(host_orders["amount"], backend) as amt, \
            put(host_orders["score"], backend) as score, put(host_customers["id"], backend) as cust_id, \
            put(host_customers["region"], backend) as region:
        res_orders = {"customer_id": cid, "amount": amt, "score": score}
        res_customers = {"id": cust_id, "region": region}

        assert np.array_equal(syn_group(res_orders, backend), expected_group), "GROUP BY khác SQLite"
        assert syn_join(res_orders, res_customers, backend) == tuple(expected_join), "JOIN khác SQLite"
        assert np.array_equal(syn_sort(res_orders, backend), expected_sort), "ORDER BY khác SQLite"

        row["resident_group"] = median_ms(lambda: syn_group(res_orders, backend), repeats)
        row["resident_join"] = median_ms(lambda: syn_join(res_orders, res_customers, backend), repeats)
        row["resident_sort"] = median_ms(lambda: syn_sort(res_orders, backend), repeats)

    row["compute_host_group"] = median_ms(lambda: syn_group(host_orders, backend), repeats)
    row["compute_host_join"] = median_ms(lambda: syn_join(host_orders, host_customers, backend), repeats)
    row["compute_host_sort"] = median_ms(lambda: syn_sort(host_orders, backend), repeats)
    for q in needs:
        row[f"cold_{q}"] = round(row[f"load_{q}"] + row[f"compute_host_{q}"], 2)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sizes", nargs="*", type=int, default=[100_000, 1_000_000, 4_000_000])
    parser.add_argument("--backend", default="gpu")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    rows = []
    for n in args.sizes:
        row = run(n, args.backend, args.repeats)
        rows.append(row)
        print(json.dumps(row), flush=True)
    out = {"backend": args.backend, "repeats": args.repeats, "seed": SEED, "unit": "ms",
           "python": sys.version.split()[0], "numpy": np.__version__,
           "sqlite": sqlite3.sqlite_version, "machine": platform.node(), "rows": rows}
    (HERE / f"results_{args.backend}.json").write_text(json.dumps(out, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
