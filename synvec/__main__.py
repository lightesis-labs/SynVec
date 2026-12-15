"""Dòng lệnh SynVec.

  python -m synvec init    --config cfg.json          (tạo cấu hình mới, in khoá quản trị một lần)
  python -m synvec serve   --config cfg.json
  python -m synvec newkey  --config cfg.json --tenant demo --role admin     (in khoá một lần, chỉ lưu băm)
  python -m synvec backup  --config cfg.json --tenant demo --name kb --dest D:/bk/kb-1   (máy chủ phải tắt)
  python -m synvec restore --config cfg.json --tenant demo --name kb --src D:/bk/kb-1    (máy chủ phải tắt)
  python -m synvec newkey  --config cfg.json --role metrics  (khoá người vận hành, chỉ đọc /metrics của mọi dự án)
  python -m synvec build-native                              (tuỳ chọn: quét trên CPU nhanh hơn, cần rustc)
  python -m synvec mcp     --url http://127.0.0.1:7700       (máy chủ MCP cho công cụ AI; khoá ở SYNVEC_KEY)
Khi máy chủ đang chạy, sao lưu qua mạng: POST /v1/collections/<tên>/backup (quyền admin).
"""
import argparse
import io
import json
import secrets
import signal
import subprocess
import sys
from pathlib import Path

from . import mcp_server, native
from .collection import BadRequest
from .server import ROLES, check_config, hash_key, load_config, open_database, serve


def utf8_output():
    """Windows: đầu ra bị chuyển hướng (dịch vụ, trình cài đặt) mặc định là cp1252 nên in tiếng Việt sẽ sập; với init
    thì sập sau khi đã ghi cấu hình, mất luôn khoá quản trị."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")


def save_config(path, cfg):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def add_key(cfg, tenant, role):
    """Thêm một khoá mới vào cấu hình; trả khoá (cấu hình chỉ giữ bản băm). Quyền metrics không thuộc dự án nào."""
    key = secrets.token_urlsafe(32)
    if role == "metrics":
        cfg.setdefault("metrics_keys", []).append(hash_key(key))
    else:
        cfg.setdefault("tenants", {}).setdefault(tenant, {}).setdefault("keys", {})[hash_key(key)] = role
    return key


def stop_on_sigterm():
    """`docker stop` và trình quản lý dịch vụ gửi SIGTERM; tiến trình số 1 trong container bỏ qua tín hiệu không có
    hàm xử lý. Ném SystemExit để đóng cơ sở dữ liệu đàng hoàng."""
    def stop(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)


def init(a):
    path = Path(a.config).resolve()
    if path.exists():
        sys.exit(f"lỗi: đã có {path}; thêm khoá bằng lệnh newkey")
    root = Path(a.root).resolve() if a.root else path.parent / "synvec-data"
    cfg = dict(root=str(root), host=a.host, port=a.port, gpu="auto")
    key = add_key(cfg, a.tenant, "admin")
    check_config(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_config(path, cfg)
    print(f"Đã tạo {path}\nKhoá quản trị của dự án {a.tenant} (chỉ hiện lần này): {key}", flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["mcp"]:                 # MCP tự đọc tham số và giữ đầu ra chuẩn cho giao thức
        mcp_server.main(argv[1:])
        return
    utf8_output()
    ap = argparse.ArgumentParser(prog="synvec")
    sub = ap.add_subparsers(dest="cmd", required=True)
    first = sub.add_parser("init")
    first.add_argument("--config", required=True)
    first.add_argument("--root", help="thư mục dữ liệu (mặc định: synvec-data cạnh tệp cấu hình)")
    first.add_argument("--host", default="127.0.0.1")
    first.add_argument("--port", type=int, default=7700)
    first.add_argument("--tenant", default="default")
    sub.add_parser("build-native", help="dịch đoạn mã máy quét trên CPU (cần rustc)")
    sub.add_parser("mcp", help="máy chủ MCP (stdio) cho công cụ AI; xem `synvec mcp --help`")
    for name in ("serve", "newkey", "backup", "restore"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        if name == "newkey":
            p.add_argument("--tenant", help="bắt buộc, trừ --role metrics")
            p.add_argument("--role", required=True, choices=sorted([*ROLES, "metrics"]))
        if name in ("backup", "restore"):
            p.add_argument("--tenant", required=True)
            p.add_argument("--name", required=True)
            p.add_argument("--dest" if name == "backup" else "--src", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "init":
        init(a)
        return
    if a.cmd == "build-native":
        try:
            print(f"Đã dựng {native.build()}")
        except (RuntimeError, OSError, subprocess.CalledProcessError) as e:
            sys.exit(f"lỗi: {e}")
        return
    if a.cmd == "newkey":
        if (a.tenant is None) != (a.role == "metrics"):
            ap.error("--role metrics không nhận --tenant; các quyền khác bắt buộc có --tenant")
        path = Path(a.config)
        cfg = json.loads(path.read_text(encoding="utf-8"))
        key = add_key(cfg, a.tenant, a.role)
        check_config(cfg)
        save_config(path, cfg)
        print(key)
        return
    cfg = load_config(a.config)
    if a.cmd == "serve":
        def ready(httpd, db, followers):
            host, port = httpd.server_address[:2]
            print(f"SynVec đang nghe {httpd.scheme}://{host}:{port}  gpu={db.gpu.name if db.gpu else 'không (CPU)'}  "
                  f"bộ sưu tập={len(db.cols)}  bản sao theo={len(followers)}", flush=True)
        stop_on_sigterm()
        serve(cfg, ready)
        return
    try:
        db = open_database(dict(cfg, snapshot_every_s=0, keep_warm_ms=0))
        try:
            if a.cmd == "backup":
                print(json.dumps(db.backup(a.tenant, a.name, a.dest), ensure_ascii=False))
            else:
                print(json.dumps(db.restore(a.tenant, a.name, a.src).info(), ensure_ascii=False))
        finally:
            db.close()
    except (KeyError, BadRequest) as e:
        sys.exit(f"lỗi: {e.args[0]}")


if __name__ == "__main__":
    main()
