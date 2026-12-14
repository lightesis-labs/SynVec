"""Đối thủ mạnh hơn SQLite: DuckDB (cột, nhiều luồng) chạy cùng 3 truy vấn, dữ liệu như
sql_vs_synbit.py. Cột nằm sẵn trong DuckDB (bảng trong bộ nhớ) so với cột nằm sẵn trên card.

    python duckdb_vs_synbit.py [N ...]
"""
import json
import statistics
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
REPEATS = 5


def main(sizes):
    rows = []
    for n in sizes:
        orders, customers = make_data(n)
        con = duckdb.connect()
        ids = np.arange(n, dtype=np.int32)
        con.register("o_np", {"id": ids, **orders})
        con.register("c_np", customers)
        con.execute("CREATE TABLE orders AS SELECT * FROM o_np")
        con.execute("CREATE TABLE customers AS SELECT * FROM c_np")

        def group():
            return np.array(con.execute(
                "SELECT customer_id, COUNT(*), SUM(amount), MAX(amount) FROM orders "
                "GROUP BY customer_id ORDER BY customer_id").fetchall(), dtype=np.int64)

        def join():
            return con.execute("SELECT COUNT(*), SUM(c.region) FROM orders o "
                               "JOIN customers c ON c.id = o.customer_id").fetchone()

        def sort():
            return con.execute("SELECT id FROM orders ORDER BY score, id").fetchnumpy()["id"]

        row = {"n": n, "duck_group": median_ms(group, REPEATS),
               "duck_join": median_ms(join, REPEATS), "duck_sort": median_ms(sort, REPEATS)}
        with put(orders["customer_id"]) as cid, put(orders["amount"]) as amt, \
                put(orders["score"]) as score, put(customers["id"]) as cust, \
                put(customers["region"]) as region:
            o = {"customer_id": cid, "amount": amt, "score": score}
            c = {"id": cust, "region": region}
            assert np.array_equal(syn_group(o, "gpu"), group()), "GROUP BY khác DuckDB"
            assert syn_join(o, c, "gpu") == tuple(join()), "JOIN khác DuckDB"
            assert np.array_equal(np.asarray(read(tables.argsort(score))), sort()), "ORDER BY khác"
            row["synbit_group"] = median_ms(lambda: syn_group(o, "gpu"), REPEATS)
            row["synbit_join"] = median_ms(lambda: syn_join(o, c, "gpu"), REPEATS)
            row["synbit_sort"] = median_ms(lambda: syn_sort(o, "gpu"), REPEATS)
        rows.append(row)
        print(json.dumps(row), flush=True)
    (HERE / "results_duckdb.json").write_text(
        json.dumps({"duckdb": duckdb.__version__, "repeats": REPEATS, "unit": "ms", "rows": rows},
                   indent=1), encoding="utf8")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [1_000_000, 4_000_000, 16_000_000])
