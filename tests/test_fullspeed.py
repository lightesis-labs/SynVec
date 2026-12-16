"""Máy chủ xin chạy đủ tốc độ lúc khởi động, trừ khi cấu hình tắt."""
import unittest
from unittest import mock

from synvec import server


class Stop(Exception):
    """Dừng serve() ngay trước khi mở dữ liệu: bài này chỉ xét phần khởi động."""


@mock.patch.object(server, "open_database", side_effect=Stop)
@mock.patch.object(server, "full_speed")
class TestFullSpeed(unittest.TestCase):
    def test_on_by_default(self, full_speed, _):
        with self.assertRaises(Stop):
            server.serve({})
        full_speed.assert_called_once()

    def test_switched_off(self, full_speed, _):
        with self.assertRaises(Stop):
            server.serve(dict(full_speed=False))
        full_speed.assert_not_called()

    def test_refusal_is_logged_and_startup_continues(self, full_speed, _):
        full_speed.side_effect = OSError("bị từ chối")
        with mock.patch.object(server.K, "log") as log, self.assertRaises(Stop):
            server.serve({})
        self.assertIn(full_speed.side_effect, log.call_args.args)

    def test_only_booleans(self, full_speed, _):
        with self.assertRaises(ValueError):
            server.serve(dict(full_speed="no"))
        full_speed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
