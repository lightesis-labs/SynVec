"""Khoá độc quyền thư mục dữ liệu: hai tiến trình cùng mở sẽ cấp trùng seq và ghi đè tệp vector của nhau.
Hệ điều hành tự nhả khoá khi tiến trình chết, nên sập xong mở lại được ngay."""
import os

if os.name == "nt":
    import msvcrt

    def _lock(f):
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(f):
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(f):
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(f):
        fcntl.flock(f, fcntl.LOCK_UN)


class FolderLock:
    def __init__(self, folder):
        """Ném OSError nếu tiến trình (hoặc đối tượng) khác đang giữ thư mục này."""
        self.f = open(folder / "LOCK", "a+b")
        try:
            _lock(self.f)
        except OSError:
            self.f.close()
            raise

    def close(self):
        if not self.f.closed:
            _unlock(self.f)
            self.f.close()
