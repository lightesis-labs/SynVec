"""Đo thông lượng cổng HTTP của SynVec khi nhiều người hỏi cùng lúc.

Máy chủ chạy ở tiến trình riêng (`python -m synvec serve`), người hỏi chạy ở nhiều tiến trình khác (không tranh GIL
với nhau hay với máy chủ), mỗi người hỏi giữ một kết nối HTTP/1.1. Có --baseline thì hai bản mã (bản đang sửa và bản
đối chứng) cùng chạy, được đo xen kẽ từng lượt để máy bận đột xuất ảnh hưởng cả hai như nhau; số ghi là trung vị.

  python bench_http.py --rows 1000 --gpu none                       (gần như chỉ đo phần HTTP)
  python bench_http.py --rows 1000000 --gpu 0 --baseline <thư mục bản cũ>

--baseline là thư mục chứa gói `synvec` bản cũ, ví dụ `git archive HEAD synvec | tar -x -C <thư mục>`.
"""
import argparse
import base64
import hashlib
import http.client
import json
import multiprocessing
import os
import platform
import re
import shutil
import ssl
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from synvec.fullspeed import full_speed

HERE = Path(__file__).resolve().parent
KEY = "bench-key"
BATCH_ROWS = 8192


def connect(url, cafile):
    scheme, rest = url.split("://", 1)
    host, port = rest.rsplit(":", 1)
    if scheme == "https":
        return http.client.HTTPSConnection(host, int(port), timeout=60, context=ssl.create_default_context(cafile=cafile))
    return http.client.HTTPConnection(host, int(port), timeout=60)


def call(conn, method, path, body=None):
    conn.request(method, path, body=body, headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    r = conn.getresponse()
    data = r.read()
    if r.status >= 300:
        raise RuntimeError(f"{method} {path}: {r.status} {data[:200]!r}")
    return data


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, "<f4").tobytes()).decode()


def request_of(workload, dim, rng):
    """(phương thức, đường dẫn, thân) của một yêu cầu; thân dựng sẵn để người hỏi không tốn CPU mã hoá lúc đo."""
    if workload == "health":
        return "GET", "/v1/health", None
    q = rng.standard_normal(dim).astype(np.float32)
    vector = {"vector_b64": b64(q)} if workload == "search" else {"vector": [round(float(x), 6) for x in q]}
    return "POST", "/v1/collections/bench/search", json.dumps(dict(vector, k=10)).encode()


def load_process(url, cafile, workload, dim, threads, seed, start, seconds, out):
    full_speed()
    rng = np.random.default_rng(seed)
    requests = [request_of(workload, dim, rng) for _ in range(32)]
    lat, failed = [], []

    def user(n):
        conn = connect(url, cafile)
        mine = []
        try:
            call(conn, *requests[0])            # mở kết nối trước giờ bắt đầu
            while time.time() < start:
                time.sleep(0.001)
            i = n
            while time.time() < start + seconds:
                t0 = time.perf_counter()
                call(conn, *requests[i % len(requests)])
                mine.append(time.perf_counter() - t0)
                i += 1
        except Exception as e:
            failed.append(repr(e))
        finally:
            conn.close()
            lat.extend(mine)

    ths = [threading.Thread(target=user, args=(i,)) for i in range(threads)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    out.put((lat, failed))


def measure(server, workload, dim, clients, seconds, max_procs):
    procs = min(clients, max_procs)
    out = multiprocessing.Queue()
    start = time.time() + 2.0 + 0.05 * procs       # đủ cho các tiến trình khởi động và nối xong
    ps = [multiprocessing.Process(target=load_process,
                                  args=(server.url, server.cafile, workload, dim, clients // procs + (i < clients % procs),
                                        1000 + i, start, seconds, out))
          for i in range(procs)]
    for p in ps:
        p.start()
    got = [out.get(timeout=seconds + 180) for _ in ps]
    for p in ps:
        p.join()
    lat = np.array([x for part, _ in got for x in part])
    failed = [f for _, part in got for f in part]
    if failed or not len(lat):
        raise RuntimeError(f"{workload} {clients} người hỏi: {failed[:3] or 'không có câu nào xong'}")
    return dict(qps=len(lat) / seconds, p50_ms=float(np.percentile(lat, 50) * 1000),
                p99_ms=float(np.percentile(lat, 99) * 1000))


class Server:
    """Một máy chủ SynVec (mã ở thư mục `code`) chạy ở tiến trình riêng, có sẵn bộ sưu tập "bench"."""

    def __init__(self, code, root, args):
        self.cafile = args.tls_cert
        cfg = dict(root=str(root / "data"), host="127.0.0.1", port=0, gpu=args.gpu, snapshot_every_s=0,
                   tenants={"bench": {"keys": {hashlib.sha256(KEY.encode()).hexdigest(): "admin"}}})
        if not args.cache:      # mỗi người hỏi quay vòng 32 câu: để đệm kết quả bật thì số đo chỉ là tốc độ đọc đệm
            cfg["result_cache"] = 0
        if args.tls_cert:
            cfg.update(tls_cert=args.tls_cert, tls_key=args.tls_key)
        root.mkdir(parents=True)
        (root / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")
        # mã cần đo đứng trước; giữ phần còn lại vì SynBit có thể được tìm qua PYTHONPATH (như trong ảnh Docker)
        search = [str(code)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(search), PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        beside = HERE.parent / "SynBit"     # bản đối chứng nằm chỗ khác nên không tự tìm thấy SynBit cạnh nó
        if beside.is_dir():
            env.setdefault("SYNBIT_ROOT", str(beside))
        self.log = root / "server.log"
        self.err = open(self.log, "w", encoding="utf-8")
        # bản đối chứng cũ chưa tự xin đủ tốc độ: xin hộ, nạp theo đường dẫn để `synvec` vẫn là bản mã cần đo
        serve = (f"import runpy; runpy.run_path({str(HERE / 'synvec' / 'fullspeed.py')!r})['full_speed'](); "
                 "runpy.run_module('synvec', run_name='__main__', alter_sys=True)")
        self.proc = subprocess.Popen([sys.executable, "-c", serve, "serve", "--config", str(root / "cfg.json")],
                                     cwd=code, env=env, stdout=subprocess.PIPE, stderr=self.err, encoding="utf-8")
        line = self.proc.stdout.readline()
        found = re.search(r"https?://\S+", line)
        if not found:
            self.stop()
            raise RuntimeError(f"máy chủ không khởi động: {self.log.read_text(encoding='utf-8')[-2000:]}")
        self.url = found.group(0)

    def fill(self, rows, dim):
        conn = connect(self.url, self.cafile)
        try:
            call(conn, "POST", "/v1/collections", json.dumps(dict(name="bench", dim=dim, normalize=True)).encode())
            for first in range(0, rows, BATCH_ROWS):
                n = min(BATCH_ROWS, rows - first)
                v = np.random.default_rng(first).standard_normal((n, dim)).astype(np.float32)
                body = dict(ids=list(range(first, first + n)), vectors_b64=b64(v))
                call(conn, "POST", "/v1/collections/bench/upsert", json.dumps(body).encode())
        finally:
            conn.close()

    def stop(self):
        self.proc.terminate()
        self.proc.wait(30)
        self.err.close()


def gpu_name():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f"không hỏi được: {e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--gpu", default="none", help="số thứ tự card, hoặc none để chạy CPU")
    ap.add_argument("--clients", default="1,8,16,64")
    ap.add_argument("--workloads", default="health,search,search_json")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--procs", type=int, default=8, help="số tiến trình người hỏi tối đa")
    ap.add_argument("--baseline", help="thư mục chứa gói synvec bản đối chứng")
    ap.add_argument("--tls-cert", help="đo qua HTTPS (chứng chỉ tự ký cho 127.0.0.1)")
    ap.add_argument("--tls-key")
    ap.add_argument("--cache", action="store_true", help="bật đệm kết quả (mặc định tắt vì vòng 32 câu lặp lại; cần bản mã có result_cache)")
    ap.add_argument("--label", help="tên lượt đo trong tệp kết quả")
    ap.add_argument("--out", default=str(HERE / "results_http.json"))
    args = ap.parse_args()
    args.gpu = None if args.gpu == "none" else int(args.gpu)

    tmp = Path(tempfile.mkdtemp(prefix="synvec_http_"))
    codes = {"new": HERE} | ({"baseline": Path(args.baseline).resolve()} if args.baseline else {})
    servers, runs = {}, []
    try:
        for name, code in codes.items():
            servers[name] = Server(code, tmp / name, args)
            servers[name].fill(args.rows, args.dim)
        for workload in args.workloads.split(","):
            for clients in map(int, args.clients.split(",")):
                got = {name: [] for name in servers}
                for i in range(args.rounds):
                    order = list(servers) if i % 2 == 0 else list(servers)[::-1]
                    for name in order:
                        got[name].append(measure(servers[name], workload, args.dim, clients, args.seconds, args.procs))
                for name, samples in got.items():
                    row = dict(server=name, workload=workload, clients=clients)
                    for field in samples[0]:
                        row[field] = round(statistics.median(s[field] for s in samples), 3)
                    row["qps_rounds"] = [round(s["qps"]) for s in samples]
                    runs.append(row)
                    print(f"{workload:12s} {clients:3d} người hỏi  {name:8s} {row['qps']:8.0f} câu/giây  "
                          f"p50 {row['p50_ms']:.2f} ms  p99 {row['p99_ms']:.2f} ms", flush=True)
    finally:
        for s in servers.values():
            s.stop()
        shutil.rmtree(tmp, ignore_errors=True)        # Windows: tệp có thể còn bị giữ vài trăm ms sau khi tắt

    out = Path(args.out)
    all_runs = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    label = args.label or f"rows={args.rows} gpu={args.gpu} tls={bool(args.tls_cert)}"
    all_runs[label] = dict(
        method="máy chủ ở tiến trình riêng; người hỏi keep-alive ở nhiều tiến trình; lượt đo xen kẽ, lấy trung vị; "
               "k=10, vector ngẫu nhiên chuẩn hoá",
        os=platform.platform(), python=platform.python_version(), numpy=np.__version__, cpus=os.cpu_count(),
        gpu=None if args.gpu is None else gpu_name(), rows=args.rows, dim=args.dim, seconds=args.seconds,
        rounds=args.rounds, client_processes=args.procs, at=time.strftime("%Y-%m-%d %H:%M"), runs=runs)
    out.write_text(json.dumps(all_runs, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
