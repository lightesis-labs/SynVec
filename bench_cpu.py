"""Đo tìm kiếm SynVec trên CPU (không dùng card) qua đúng đường người dùng gọi: Database(gpu=None) -> Collection.search.

Dữ liệu: Cohere x 768 chiều (synvec_paths.DATA), mặc định 1 triệu hàng trong một đoạn, một cột "g" ngẫu nhiên 0..99
(hạt giống 2026). Kho dựng một lần ở --root rồi dùng lại. Mỗi lần chạy thêm một "lượt" vào results_cpu_scan.json dưới
tên --label; kèm mã băm của mọi kết quả (id + bit của điểm) để thấy hai bản cho ra giống từng bit.

So hai bản mã: chạy xen kẽ, mỗi bản vài lượt (máy chung nên tải đổi theo thời gian):
  python bench_cpu.py --repo <thư mục bản cũ> --label truoc
  python bench_cpu.py --label sau
"""
import argparse
import hashlib
import json
import os
import platform
import struct
import sys
import tempfile
import threading
from pathlib import Path
from time import perf_counter as clock

import numpy as np

HERE = Path(__file__).resolve().parent
K = 10
FILTER = {"g": [0, 9]}      # giữ khoảng 10% hàng
COARSE = 500                # số ứng viên khi tìm qua chỉ mục 1 bit
BATCH = 8                   # số câu một lần search_many
CLIENTS = 8                 # số luồng cùng hỏi khi đo thông lượng


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def build(db_dir, database, data, rows):
    base = np.load(data / "base.npy", mmap_mode="r")[:rows]
    scale = float(np.quantile(np.abs(base[::max(1, rows // 100_000)]), 0.999))
    group = np.random.default_rng(2026).integers(0, 100, len(base))
    db = database(db_dir, gpu=None, snapshot_every_s=0)
    col = db.create("bench", "c", base.shape[1], ["g"], scale=scale)
    for lo in range(0, len(base), 10_000):
        hi = min(len(base), lo + 10_000)
        col.upsert(range(lo, hi), np.asarray(base[lo:hi]), [{"g": int(g)} for g in group[lo:hi]])
        if lo % 100_000 == 0:
            log(f"  nạp {hi}/{len(base)}")
    col.snapshot()
    db.close()


def stats(seconds):
    ms = np.asarray(seconds) * 1000
    return dict(p50_ms=round(float(np.median(ms)), 2), p95_ms=round(float(np.percentile(ms, 95)), 2),
                min_ms=round(float(ms.min()), 2))


def measure(col, queries, reps, seconds):
    digest = hashlib.sha256()

    def record(hits):
        for h in hits:
            digest.update(struct.pack("<qd", h["id"], h["score"]))

    out = {}
    cases = [("mot_cau", dict(k=K)), ("loc_10pct", dict(k=K, flt=FILTER)), ("k100", dict(k=100)),
             (f"1bit_coarse{COARSE}", dict(k=K, coarse=COARSE))]
    for name, args in cases:
        for q in queries[:4]:                               # làm nóng: nạp trang vector, dựng chỉ mục 1 bit
            col.search(q, **args)
        times = []
        for rep in range(reps):
            for q in queries:
                t = clock()
                hits = col.search(q, **args)
                times.append(clock() - t)
                if rep == 0:
                    record(hits)
        out[name] = stats(times)
        log(f"  {name}: {out[name]}")

    times = []
    for rep in range(reps):
        for lo in range(0, len(queries), BATCH):
            t = clock()
            found = col.search_many(queries[lo:lo + BATCH], k=K)
            times.append((clock() - t) / len(found))
            if rep == 0:
                for hits in found:
                    record(hits)
    out[f"search_many{BATCH}_moi_cau"] = stats(times)
    log(f"  search_many: {out[f'search_many{BATCH}_moi_cau']}")

    counts, stop = [0] * CLIENTS, clock() + seconds

    def client(i):
        j = i
        while clock() < stop:
            col.search(queries[j % len(queries)], k=K)
            counts[i] += 1
            j += CLIENTS

    t = clock()
    workers = [threading.Thread(target=client, args=(i,)) for i in range(CLIENTS)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    out[f"{CLIENTS}_nguoi_hoi_cau_moi_giay"] = round(sum(counts) / (clock() - t), 1)
    log(f"  {CLIENTS} người hỏi: {out[f'{CLIENTS}_nguoi_hoi_cau_moi_giay']} câu/giây")
    out["ma_bam_ket_qua"] = digest.hexdigest()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=str(HERE), help="thư mục chứa gói synvec cần đo")
    ap.add_argument("--root", default=str(Path(tempfile.gettempdir()) / "synvec_bench_cpu"), help="nơi để kho đo")
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--queries", type=int, default=32)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=10, help="thời gian đo nhiều người hỏi")
    ap.add_argument("--label", required=True, help="tên bản đang đo, ví dụ truoc / sau")
    ap.add_argument("--out", default=str(HERE / "results_cpu_scan.json"))
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.repo).resolve()))
    sys.path.insert(1, str(HERE))
    import synvec_paths
    from synvec import Database, native

    db_dir = Path(args.root) / f"db_{args.rows}"
    if not (db_dir / "bench" / "c" / "snapshot.bin").exists():
        log("dựng kho đo (một lần)...")
        build(db_dir, Database, synvec_paths.DATA, args.rows)
    queries = np.load(synvec_paths.DATA / "queries.npy")[:args.queries]

    lib = native.load()
    native_info = "không (NumPy)"
    if lib is not None:
        native_info = native.ISA[native.isa(lib)] if hasattr(native, "can_select") and native.can_select(lib) else "bản cũ"
    db = Database(db_dir, gpu=None, snapshot_every_s=0)
    log(f"{args.label}: đoạn mã máy = {native_info}")
    run = measure(db.get("bench", "c"), queries, args.reps, args.seconds)
    db.close()

    out = Path(args.out)
    report = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    report.setdefault("may", dict(cpu=platform.processor(), threads=os.cpu_count(), platform=platform.platform(),
                                  python=platform.python_version(), numpy=np.__version__))
    report.setdefault("cach_do", dict(rows=args.rows, dim=int(queries.shape[1]), queries=args.queries, reps=args.reps,
                                      k=K, filter=FILTER, seed=2026,
                                      lenh="python bench_cpu.py [--repo <bản cũ>] --label <tên>"))
    report.setdefault("luot", []).append(dict(label=args.label, native=native_info, **run))
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
