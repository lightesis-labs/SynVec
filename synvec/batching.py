"""Gộp việc của nhiều luồng đến cùng lúc (flat combining): không có luồng điều phối riêng, không chờ cho đủ lô.

Luồng nào thấy đang rảnh thì tự làm người dẫn: lấy tối đa `limit` việc đang xếp hàng (theo thứ tự đến) và xử lý
một lượt. Việc đến trong lúc lượt đó đang chạy sẽ dồn lại cho lượt sau. Chỉ có một người gọi thì lượt của họ chạy
ngay, gồm đúng việc của họ.
"""
import threading
from collections import deque


class Job:
    done = False
    error = None


class Combiner:
    def __init__(self, lock, handle, limit):
        """handle(batch) được gọi khi đang giữ `lock`; việc chỉ được lấy khỏi hàng sau khi có khoá."""
        self.lock, self.handle, self.limit = lock, handle, limit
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
                while self.busy and not all(j.done for j in jobs):
                    self.cv.wait()
                if all(j.done for j in jobs):
                    break
                self.busy = True
            try:
                self._serve()
            finally:
                with self.cv:
                    self.busy = False
                    self.cv.notify_all()
        for j in jobs:
            if j.error is not None:
                raise j.error

    def _serve(self):
        batch = []
        try:
            with self.lock:
                with self.cv:
                    batch = [self.waiting.popleft() for _ in range(min(self.limit, len(self.waiting)))]
                    self.jobs += len(batch)
                    self.batches += 1
                self.handle(batch)
        except BaseException as e:
            for j in batch:                     # cả lượt hỏng: mỗi người gọi trong lượt đều phải biết
                j.error = e
            if not batch or not isinstance(e, Exception):
                raise
        finally:
            for j in batch:
                j.done = True
