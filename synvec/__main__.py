"""Dòng lệnh SynVec.

  python -m synvec serve   --config cfg.json
  python -m synvec newkey  --config cfg.json --tenant demo --role admin     (in khoá một lần, chỉ lưu băm)
  python -m synvec backup  --config cfg.json --tenant demo --name kb --dest D:/bk/kb-1   (máy chủ phải tắt)
  python -m synvec restore --config cfg.json --tenant demo --name kb --src D:/bk/kb-1    (máy chủ phải tắt)
Khi máy chủ đang chạy, sao lưu qua mạng: POST /v1/collections/<tên>/backup (quyền admin).
"""
import argparse
import json
import secrets
import sys
from pathlib import Path

from .collection import BadRequest
from .server import ROLES, hash_key, load_config, open_database, serve


def main(argv=None):
    ap = argparse.ArgumentParser(prog="synvec")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("serve", "newkey", "backup", "restore"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        if name == "newkey":
            p.add_argument("--tenant", required=True)
            p.add_argument("--role", required=True, choices=sorted(ROLES))
        if name in ("backup", "restore"):
            p.add_argument("--tenant", required=True)
            p.add_argument("--name", required=True)
            p.add_argument("--dest" if name == "backup" else "--src", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "newkey":
        path = Path(a.config)
        cfg = json.loads(path.read_text(encoding="utf-8"))
        key = secrets.token_urlsafe(32)
        cfg.setdefault("tenants", {}).setdefault(a.tenant, {}).setdefault("keys", {})[hash_key(key)] = a.role
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
        load_config(path)
        print(key)
        return
    cfg = load_config(a.config)
    if a.cmd == "serve":
        def ready(httpd, db, followers):
            host, port = httpd.server_address[:2]
            print(f"SynVec đang nghe http://{host}:{port}  gpu={db.gpu.name if db.gpu else 'không (CPU)'}  "
                  f"bộ sưu tập={len(db.cols)}  bản sao theo={len(followers)}", flush=True)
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
