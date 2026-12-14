"""Ảnh chụp cột 8 bit và khởi động nguội: tắt hẳn rồi bật lại đến lúc trả lời được câu hỏi đầu tiên.

So ba cách bật lại, mỗi cách chạy trong MỘT TIẾN TRÌNH MỚI (tính cả nạp thư viện, khởi tạo card, biên dịch nhân):
  rebuild   đọc bản float32 từ SSD (không đệm), tính thang, nén 8 bit, tải lên card (cách cũ, 5–21 s ở thí nghiệm dọn).
  snapshot  đọc ảnh chụp từ SSD (không đệm), kiểm CRC32, tải thẳng lên card. Xếp lại 50 ứng viên đọc float32 TỪ SSD
            trong lúc một luồng nền nạp dần bản float32 vào RAM; nạp xong thì chuyển sang xếp lại từ RAM.
  snapshot_buffered  như trên nhưng đọc ảnh chụp qua bộ nhớ đệm (khởi động lại mà hệ điều hành còn giữ tệp).
Kiểm: kết quả mọi câu của cả ba cách phải GIỐNG HỆT NumPy độc lập (có 1% hàng đã xoá được lưu trong ảnh chụp);
tệp hỏng (lật 1 byte ở phần cột, lật 1 byte tiêu đề, bị cắt cụt) phải bị TỪ CHỐI, không nạp lặng lẽ.

Định dạng ảnh chụp (little-endian): [0,4096) tiêu đề = magic "SVSNAP01", version u32, n u32, dim u32, words u32,
scale f32, seq u64, col_bytes u64, alive_bytes u64, crc32 phần dữ liệu u32, crc32 của tiêu đề u32; rồi cột 8 bit
(words × n u32, cột-trước, như trên card) làm tròn lên 4096; rồi n byte đánh dấu sống (1/0) làm tròn lên 4096.
Ghi vào tệp tạm, fsync, rồi đổi tên (hoặc có ảnh chụp đầy đủ, hoặc không có gì).

Chạy: cd H:\\SynVec; python snapshot_cold.py [--reps 3]
Chỉ Windows (đọc không đệm bằng cờ NO_BUFFERING).
"""
import time

T0 = time.perf_counter()  # mốc của tiến trình con, trước mọi import nặng

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import zlib  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import synvec_paths  # noqa: E402

import ssd_tier  # noqa: E402

HERE = Path(__file__).resolve().parent
BASE = synvec_paths.DATA / "base.npy"
SECTOR = ssd_tier.SECTOR
SEED = 2026
DELETED = 0.01
MAGIC = b"SVSNAP01"
HEADER = struct.Struct("<8sIIIIfQQQI")  # + crc32 tiêu đề (u32) ngay sau
VERSION = 1


def up(n):
    return -(-n // SECTOR) * SECTOR


def ms(xs):
    return [round(float(x), 3) for x in np.percentile(xs, [50, 95, 99, 100])]


class Refused(Exception):
    pass


def write_snapshot(path, col, alive, scale, dim, seq):
    """col: uint32 [words, n]; alive: bool [n]. Ghi tệp tạm, fsync, đổi tên. Trả giây."""
    start = time.perf_counter()
    words, n = col.shape
    col_bytes, alive_bytes = col.nbytes, n
    flat = np.ascontiguousarray(col).reshape(-1).view(np.uint8)
    alive_b = alive.astype(np.uint8)
    crc = zlib.crc32(alive_b, zlib.crc32(flat))
    head = HEADER.pack(MAGIC, VERSION, n, dim, words, scale, seq, col_bytes, alive_bytes, crc)
    head += struct.pack("<I", zlib.crc32(head))
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(head.ljust(SECTOR, b"\0"))
        step = 64 << 20
        for lo in range(0, col_bytes, step):
            f.write(memoryview(flat[lo:lo + step]))
        f.write(b"\0" * (up(col_bytes) - col_bytes))
        f.write(memoryview(alive_b))
        f.write(b"\0" * (up(alive_bytes) - alive_bytes))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return time.perf_counter() - start


def read_into(path, offset, buf, direct):
    """Đọc len(buf) byte từ offset vào buf (đã căn sector). direct=True: không qua bộ nhớ đệm. Trả số byte đọc được."""
    got, step = 0, 8 << 20
    if direct:
        raw = ssd_tier.Raw(path)
        try:
            while got < buf.nbytes:
                part = min(step, buf.nbytes - got)
                n = raw.read_at(offset + got, buf[got:got + part])
                got += n
                if n < part:
                    break
        finally:
            raw.close()
    else:
        with open(path, "rb", buffering=0) as f:
            f.seek(offset)
            while got < buf.nbytes:
                n = f.readinto(memoryview(buf[got:got + step]))
                if not n:
                    break
                got += n
    return got


def load_snapshot(path, direct, phases):
    """Đọc, kiểm, trả (col uint32 [words, n] nằm trong bộ đệm căn sector, alive bool, scale, dim, seq). Hỏng thì Refused."""
    t = time.perf_counter()
    size = os.path.getsize(path)
    head = ssd_tier.aligned(SECTOR)
    if read_into(path, 0, head, direct) < HEADER.size + 4:
        raise Refused("tiêu đề bị cụt")
    hb = bytes(head[:HEADER.size + 4])
    if zlib.crc32(hb[:HEADER.size]) != struct.unpack_from("<I", hb, HEADER.size)[0]:
        raise Refused("tiêu đề sai CRC")
    magic, ver, n, dim, words, scale, seq, col_bytes, alive_bytes, crc = HEADER.unpack_from(hb)
    if magic != MAGIC or ver != VERSION:
        raise Refused("sai định dạng/phiên bản")
    if words != -(-dim // 4) or col_bytes != 4 * words * n or alive_bytes != n:
        raise Refused("tiêu đề không nhất quán")
    need = SECTOR + up(col_bytes) + up(alive_bytes)
    if size < need:
        raise Refused(f"tệp bị cắt cụt: {size} < {need}")
    buf = ssd_tier.aligned(up(col_bytes) + up(alive_bytes))
    if read_into(path, SECTOR, buf, direct) < up(col_bytes) + alive_bytes:
        raise Refused("đọc thiếu dữ liệu")
    phases["read_s"] = time.perf_counter() - t
    t = time.perf_counter()
    col_u8 = buf[:col_bytes]
    alive_u8 = buf[up(col_bytes):up(col_bytes) + alive_bytes]
    if zlib.crc32(alive_u8, zlib.crc32(col_u8)) != crc:
        raise Refused("dữ liệu sai CRC")
    phases["crc_s"] = time.perf_counter() - t
    return col_u8.view(np.uint32).reshape(words, n), alive_u8.astype(bool), scale, dim, seq


class RowsFromSsd:
    """base[rows] đọc thẳng từ SSD (không đệm)."""

    def __init__(self, path, n, dim, data_off):
        self.raw, self.rb, self.off = ssd_tier.Raw(path), dim * 4, data_off
        self.scratch = ssd_tier.aligned(2 * SECTOR)

    def __getitem__(self, rows):
        return ssd_tier.fetch_rows(self.raw, rows, self.rb, self.off, self.scratch)


def load_float32_to_ram(path, nbytes_file):
    buf = ssd_tier.aligned(up(nbytes_file))
    read_into(path, 0, buf, True)
    return buf


def child(args):
    from compaction import Engine  # noqa: PLC0415  (nặng: nạp SynBit và CUDA)
    from experiments.quant_1m import speed  # noqa: PLC0415
    from synbit.cuda import Gpu  # noqa: PLC0415

    out = {"mode": args.mode}
    phases = out["phases_s"] = {"imports": time.perf_counter() - T0}
    mm = np.load(BASE, mmap_mode="r")  # chỉ để lấy hình dạng và vị trí dữ liệu, không đọc nội dung
    n, dim = mm.shape
    data_off = mm.offset
    file_bytes = os.path.getsize(BASE)
    queries = np.load(synvec_paths.DATA / "queries.npy")[:args.queries]
    alive = np.load(args.alive)
    t = time.perf_counter()
    gpu = Gpu(0)
    phases["gpu_init"] = time.perf_counter() - t
    ram = None
    ram_ready = {"t": None}

    if args.mode == "rebuild":
        t = time.perf_counter()
        buf = load_float32_to_ram(BASE, file_bytes)
        base = buf[data_off:data_off + n * dim * 4].view(np.float32).reshape(n, dim)
        phases["read_float32_s"] = time.perf_counter() - t
        t = time.perf_counter()
        sample = base[::max(1, n // 100_000)]
        scale = float(np.quantile(np.abs(sample), 0.999))
        phases["scale_s"] = time.perf_counter() - t
        t = time.perf_counter()
        store = speed.Store(gpu, "int8", base, None, scale)
        phases["encode_upload_s"] = time.perf_counter() - t
        ram, rows_source = base, base
        ram_ready["t"] = time.perf_counter() - T0
        if args.write_snapshot:
            out["snapshot_write_s"] = write_snapshot(args.write_snapshot, store.col, alive, scale, dim, 1)
            out["snapshot_bytes"] = os.path.getsize(args.write_snapshot)
    else:
        direct = args.mode == "snapshot"
        try:
            col, alive_file, scale, dim_s, seq = load_snapshot(args.snapshot, direct, phases)
        except Refused as e:
            out["refused"] = str(e)
            print(json.dumps(out))
            return
        if dim_s != dim or col.shape[1] != n or not np.array_equal(alive_file, alive):
            out["refused"] = "ảnh chụp không khớp kho vector/đánh dấu sống"
            print(json.dumps(out))
            return
        t = time.perf_counter()
        store = speed.Store.__new__(speed.Store)
        store.kind, store.n, store.dim, store.mean, store.scale = "int8", n, dim, None, scale
        store.words = col.shape[0]
        store.d_col = gpu.alloc(col.nbytes).upload(col)
        gpu.sync()
        store.bytes = store.d_col.nbytes
        phases["upload_s"] = time.perf_counter() - t
        rows_source = RowsFromSsd(BASE, n, dim, data_off)

        def warm():
            nonlocal ram
            buf = load_float32_to_ram(BASE, file_bytes)
            ram = buf[data_off:data_off + n * dim * 4].view(np.float32).reshape(n, dim)
            ram_ready["t"] = time.perf_counter() - T0

        loader = threading.Thread(target=warm, daemon=True)

    t = time.perf_counter()
    engine = Engine.__new__(Engine)
    engine.gpu, engine.base, engine.scale, engine.store = gpu, rows_source, scale, store
    engine.n_full, engine.alive, engine.vec_row = n, alive, np.arange(n)
    engine.search = speed.Search(gpu, store, "synbit", 1)
    phases["search_init_s"] = time.perf_counter() - t

    if args.mode != "rebuild":
        loader.start()
    log = []       # (giây từ khi tiến trình bắt đầu, độ trễ ms, nguồn xếp lại)
    answers = {"first_pass": None, "after_ram": None}

    def one(j, source):
        engine.base = ram if source == "ram" else rows_source
        s = time.perf_counter()
        rows = engine.top(queries[j], alive)[0]
        lat = (time.perf_counter() - s) * 1e3
        log.append((round(s - T0, 4), round(lat, 3), source))
        return rows.tolist()

    src = "ram" if args.mode == "rebuild" else "ssd"
    answers["first_pass"] = [one(j, src) for j in range(len(queries))]
    out["first_answer_s"] = log[0][0] + log[0][1] / 1e3
    if args.mode == "rebuild":
        out["ready_s"] = out["first_answer_s"]
        for _ in range(3):
            for j in range(len(queries)):
                one(j, "ram")
    else:
        # tiếp tục hỏi bằng SSD đến khi RAM nạp xong (tối đa 60 s), rồi thêm hai lượt bằng RAM
        deadline = time.perf_counter() + 60
        j = 0
        while ram is None and time.perf_counter() < deadline:
            one(j % len(queries), "ssd")
            j += 1
        if ram is None:
            out["refused"] = "RAM chưa nạp xong sau 60 s"
            print(json.dumps(out))
            return
        answers["after_ram"] = [one(j, "ram") for j in range(len(queries))]
        for _ in range(2):
            for j in range(len(queries)):
                one(j, "ram")
    out["ram_ready_s"] = ram_ready["t"]
    ssd = [r[1] for r in log if r[2] == "ssd"]
    ram_l = [r[1] for r in log if r[2] == "ram"]
    out["latency_ms_ssd_rerank"] = ms(ssd) if ssd else None
    out["latency_ms_ram_rerank"] = ms(ram_l) if ram_l else None
    out["queries_during_warmup"] = len(ssd)
    out["answers"] = answers
    out["process_s"] = time.perf_counter() - T0
    print(json.dumps(out))


def run_child(mode, tmp, extra=()):
    cmd = [sys.executable, str(Path(__file__).resolve()), "child", "--mode", mode,
           "--alive", str(tmp / "alive.npy"), "--snapshot", str(tmp / "snap.bin"), *extra]
    env = dict(os.environ, PYTHONPATH=str(HERE))
    start = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(HERE))
    wall = time.perf_counter() - start
    line = [x for x in p.stdout.splitlines() if x.startswith("{")]
    if p.returncode != 0 or not line:
        raise SystemExit(f"tiến trình con lỗi ({mode}): {p.returncode}\n{p.stdout[-800:]}\n{p.stderr[-1500:]}")
    res = json.loads(line[-1])
    res["wall_s"] = wall
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    c = sub.add_parser("child")
    c.add_argument("--mode", required=True)
    c.add_argument("--alive", required=True)
    c.add_argument("--snapshot", required=True)
    c.add_argument("--queries", type=int, default=32)
    c.add_argument("--write-snapshot", default=None)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tmp", type=Path, default=HERE / "snap_tmp")
    args = ap.parse_args()
    if args.cmd == "child":
        return child(args)
    sys.stdout.reconfigure(encoding="utf-8")

    from compaction import Reference  # noqa: PLC0415

    base = np.load(BASE, mmap_mode="r")
    n, dim = base.shape
    queries = np.load(synvec_paths.DATA / "queries.npy")[:32]
    sample = base[::max(1, n // 100_000)]
    scale = float(np.quantile(np.abs(sample), 0.999))
    rng = np.random.default_rng(SEED)
    alive = rng.random(n) >= DELETED
    args.tmp.mkdir(exist_ok=True)
    np.save(args.tmp / "alive.npy", alive)
    snap = args.tmp / "snap.bin"
    print("NumPy tham chiếu...", file=sys.stderr, flush=True)
    ref = Reference(base, queries, scale)
    want = [ref.expected(j, alive).tolist() for j in range(len(queries))]

    def check(res, label):
        for key in ("first_pass", "after_ram"):
            got = res["answers"][key]
            if got is not None:
                assert got == want, f"{label}/{key}: khác NumPy"
        res["same_as_numpy"] = True
        res.pop("answers")

    result = dict(gpu_note="RTX 4070 12 GB dùng chung với agent khác", os=platform.platform(),
                  python=platform.python_version(), numpy=np.__version__, n=n, dim=dim,
                  deleted_fraction=DELETED, deleted_rows=int((~alive).sum()), seed=SEED, scale=scale,
                  runs=[], refusals=[])
    print("dựng lần đầu và ghi ảnh chụp...", file=sys.stderr, flush=True)
    first = run_child("rebuild", args.tmp, ["--write-snapshot", str(snap)])
    check(first, "rebuild(ghi)")
    result["snapshot_write_s"] = first["snapshot_write_s"]
    result["snapshot_bytes"] = first["snapshot_bytes"]
    for rep in range(args.reps):
        for mode in ("rebuild", "snapshot", "snapshot_buffered"):
            print(f"lần {rep + 1}: {mode}", file=sys.stderr, flush=True)
            res = run_child(mode, args.tmp)
            assert "refused" not in res, res
            check(res, mode)
            result["runs"].append(res)

    # tệp hỏng phải bị từ chối
    size = snap.stat().st_size
    bad = args.tmp / "snap.bin"
    good = args.tmp / "snap_good.bin"
    os.replace(bad, good)
    cases = {"lật 1 byte giữa cột": ("flip", SECTOR + 123_456_789),
             "lật 1 byte tiêu đề": ("flip", 20),
             "lật 1 byte đánh dấu sống": ("flip", size - up(n) + 5),
             "cắt cụt 1 MiB": ("cut", size - (1 << 20))}
    for name, (kind, where) in cases.items():
        shutil.copyfile(good, bad)
        with open(bad, "r+b") as f:
            if kind == "flip":
                f.seek(where)
                b = f.read(1)
                f.seek(where)
                f.write(bytes([b[0] ^ 0x01]))
            else:
                f.truncate(where)
        res = run_child("snapshot", args.tmp)
        result["refusals"].append({"case": name, "refused": res.get("refused")})
        assert res.get("refused"), f"{name}: đã nạp tệp hỏng"
    os.replace(good, bad)
    shutil.rmtree(args.tmp, ignore_errors=True)
    with open(HERE / "results_cold_start.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
