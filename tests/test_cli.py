"""Dòng lệnh: tạo cấu hình đầu tiên, khoá, và chế độ tự nhận card."""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from synvec.__main__ import main  # noqa: E402
from synvec.server import hash_key, load_config  # noqa: E402


def run(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        main(list(argv))
    return out.getvalue()


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="synvec_cli_"))
        self.config = self.tmp / "cfg.json"

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_init_writes_a_usable_config_and_prints_the_admin_key_once(self):
        key = run("init", "--config", str(self.config)).split()[-1]
        cfg = json.loads(self.config.read_text(encoding="utf-8"))
        self.assertEqual(cfg["tenants"]["default"]["keys"], {hash_key(key): "admin"})
        self.assertEqual(Path(cfg["root"]), self.tmp.resolve() / "synvec-data")
        self.assertNotIn(key, self.config.read_text(encoding="utf-8"))

        more = run("newkey", "--config", str(self.config), "--tenant", "default", "--role", "read").strip()
        keys = load_config(self.config)["tenants"]["default"]["keys"]
        self.assertEqual(keys, {hash_key(key): "admin", hash_key(more): "read"})

    def test_redirected_output_on_a_legacy_code_page_still_shows_the_key(self):
        env = dict(os.environ, PYTHONIOENCODING="cp1252")    # như đầu ra chuyển hướng trên Windows
        done = subprocess.run([sys.executable, "-m", "synvec", "init", "--config", str(self.config)],
                              cwd=REPO, env=env, capture_output=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        key = done.stdout.decode("utf-8").split()[-1]
        cfg = json.loads(self.config.read_text(encoding="utf-8"))
        self.assertEqual(cfg["tenants"]["default"]["keys"], {hash_key(key): "admin"})

    def test_init_never_overwrites_a_config(self):
        run("init", "--config", str(self.config))
        before = self.config.read_text(encoding="utf-8")
        with self.assertRaises(SystemExit):
            run("init", "--config", str(self.config))
        self.assertEqual(self.config.read_text(encoding="utf-8"), before)

    def test_auto_gpu_follows_what_the_machine_has(self):
        run("init", "--config", str(self.config))
        for names, expected in ((["card"], 0), ([], None)):
            with mock.patch("synbit.cuda.device_names", return_value=names):
                self.assertEqual(load_config(self.config)["gpu"], expected)
        with mock.patch("synbit.cuda.device_names", side_effect=OSError("no driver")):
            self.assertIsNone(load_config(self.config)["gpu"])


    def test_metrics_key_belongs_to_no_project(self):
        run("init", "--config", str(self.config))
        key = run("newkey", "--config", str(self.config), "--role", "metrics").strip()
        cfg = load_config(self.config)
        self.assertEqual(cfg["metrics_keys"], [hash_key(key)])
        self.assertEqual(list(cfg["tenants"]), ["default"])
        before = self.config.read_text(encoding="utf-8")
        for argv in (["--role", "read"], ["--role", "metrics", "--tenant", "default"]):
            with self.subTest(argv), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                run("newkey", "--config", str(self.config), *argv)
        self.assertEqual(self.config.read_text(encoding="utf-8"), before)

if __name__ == "__main__":
    unittest.main()
