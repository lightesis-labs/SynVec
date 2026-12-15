"""Gộp việc của nhiều luồng đến cùng lúc (flat combining): không có luồng điều phối riêng, không chờ cho đủ lô.

Luồng nào thấy đang rảnh thì tự làm người dẫn: lấy việc đang xếp hàng (theo thứ tự đến) và xử lý một lượt. Cỡ lượt
tự chọn theo hàng chờ: hàng ngắn thì lấy tối đa nửa `limit` để hai lượt chạy gối nhau (nhanh hơn khi 12-16 người hỏi);
hàng dài (quá 3/4 `limit`) thì lấy cả `limit` để card làm một lượt lớn (nhanh hơn khi từ 24 người hỏi trở lên). Việc đến trong lúc lượt đó đang chạy sẽ dồn lại cho lượt sau. Chỉ có một người gọi thì lượt của họ chạy
ngay, gồm đúng việc của họ.
"""
import threading
from collections import deque


class Job:
    done = False
    taken = False                       # đã được một lượt lấy ra khỏi hàng (chưa chắc đã xong)
    error = None


class Combiner:
    def __init__(self, lock, handle, limit, after=None):
        """handle(batch) được gọi khi đang giữ `lock`; việc chỉ được lấy khỏi hàng sau khi có khoá.
        after(batch) (tuỳ chọn): phần việc còn lại của lượt, chạy ngoài khoá và sau khi đã nhả vai người dẫn, nên lượt
        sau chạy gối lên. Do chính người dẫn làm cho cả lượt (một luồng, không để mọi người hỏi cùng tranh GIL);
        lỗi ném ra của một việc được ghi vào việc đó."""
        self.lock, self.handle, self.limit, self.after = lock, handle, limit, after
        self.waiting = deque()
        self.cv = threading.Condition()
        self.busy = False
        self.jobs = self.batches = 0            # số việc và số lượt đã xử lý

    def submit(self, jobs):
        """Xếp các việc vào hàng và trả về khi tất cả đã xong; ném lỗi của lượt chứa việc của người gọi."""
        with self.cv:
            self.waiting.extend(jobs)
        while True:
            with self.cv:
                while not all(j.done for j in jobs) and (self.busy or all(j.taken for j in jobs)):
                    self.cv.wait()
                if all(j.done for j in jobs):
                    break
                self.busy = True
            batch = []
            try:
                batch = self._serve()
            finally:
                with self.cv:
                    self.busy = False
                    self.cv.notify_all()
                self._complete(batch)
        for j in jobs:
            if j.error is not None:
                raise j.error

    def _complete(self, batch):
        try:
            if self.after is not None:
                for j in batch:
                    if j.error is None:
                        try:
                            self.after(j)
                        except Exception as e:
                            j.error = e
        finally:
            with self.cv:
                for j in batch:
                    j.done = True
                self.cv.notify_all()

    def _size(self, queued):
        half = max(1, self.limit // 2)
        take = self.limit if queued > half + half // 2 else half
        return min(take, queued)

    def _serve(self):
        batch = []
        try:
            with self.lock:
                with self.cv:
                    batch = [self.waiting.popleft() for _ in range(self._size(len(self.waiting)))]
                    for j in batch:
                        j.taken = True
                    self.jobs += len(batch)
                    self.batches += 1
                self.handle(batch)
        except BaseException as e:
            for j in batch:                     # cả lượt hỏng: mỗi người gọi trong lượt đều phải biết
                j.error = e
            if not batch or not isinstance(e, Exception):
                for j in batch:
                    j.done = True
                raise
        return batch
