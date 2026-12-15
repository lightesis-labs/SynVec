"""HTTP/1.1 và TLS cho máy chủ: đọc yêu cầu, trả lời bằng một lần ghi, chặn bên gọi gửi chậm hoặc gửi bậy.

Không dùng http.server: thư viện đó phân tích phần đầu bằng bộ đọc thư điện tử và ghi đầu, thân thành hai lần (trên
Linux mỗi yêu cầu kẹt ~44 ms vì thuật toán Nagle chờ bên nhận xác nhận).

Phần xử lý (`app`) do người dùng mô-đun đưa vào:
  app.admit(request) -> who          chỉ dựa vào phần đầu; ném HttpError để từ chối trước khi nhận thân
  app.answer(request, who, body) -> (mã, bytes, kiểu nội dung)        không ném lỗi
  app.observe(request|None, who, mã, giây)                            gọi một lần cho mỗi yêu cầu, trước khi trả lời
"""
import json
import os
import re
import socket
import socketserver
import ssl
import threading
import time
from email.utils import formatdate
from http import HTTPStatus

MAX_HEAD = 64 << 10                 # dòng yêu cầu + mọi tiêu đề
MAX_HEADERS = 100
METHODS = ("GET", "POST", "DELETE")
JSON_TYPE = "application/json; charset=utf-8"
PHRASES = {s.value: s.phrase for s in HTTPStatus}
TOKEN = re.compile(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+")


class HttpError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def error_reply(error):
    # thông báo có thể nhắc lại dữ liệu bên gọi gửi, kể cả nửa cặp UTF-16: ghi thành \uXXXX thay vì hỏng câu trả lời
    text = json.dumps(dict(error=str(error)), ensure_ascii=False)
    return error.status, text.encode(errors="backslashreplace"), JSON_TYPE


class Request:
    def __init__(self, method, target, version, headers):
        self.method, self.headers = method, headers
        self.path, _, self.query = target.partition("?")
        options = {t.strip().lower() for t in headers.get("connection", "").split(",")}
        self.keep_alive = "close" not in options if version == "HTTP/1.1" else "keep-alive" in options
        self.expects_continue = version == "HTTP/1.1" and headers.get("expect", "").lower() == "100-continue"
        self.length = 0                     # đặt bởi body_length()

    def body_length(self):
        value = self.headers.get("content-length") or "0"
        if not (value.isascii() and value.isdigit()) or len(value) > 18:
            raise HttpError(400, "Content-Length sai")
        if "transfer-encoding" in self.headers:          # không đọc thân chia khúc: đóng kết nối
            raise HttpError(411, "cần Content-Length (không nhận thân chia khúc)")
        self.length = int(value)


def parse_head(head):
    """Phần đầu (không gồm dòng trống cuối) -> Request. Sai cú pháp thì từ chối thay vì đoán: một proxy đứng trước
    có thể hiểu khác và tách nhầm ranh giới giữa hai yêu cầu."""
    lines = head.split(b"\r\n")
    if len(lines) - 1 > MAX_HEADERS:
        raise HttpError(431, "quá nhiều tiêu đề")
    if any(b"\r" in line or b"\n" in line or b"\0" in line for line in lines):
        raise HttpError(400, "phần đầu có ký tự điều khiển")
    first = lines[0].split(b" ")
    if len(first) != 3 or not first[1]:
        raise HttpError(400, "dòng yêu cầu sai")
    method, target, version = (part.decode("latin-1") for part in first)
    if version not in ("HTTP/1.1", "HTTP/1.0"):
        raise HttpError(505 if version.startswith("HTTP/") else 400, "chỉ nhận HTTP/1.0 và HTTP/1.1")
    headers = {}
    for line in lines[1:]:
        name, colon, value = line.partition(b":")
        if not colon or not TOKEN.fullmatch(name):          # gồm cả dòng gập và khoảng trắng trước dấu ':'
            raise HttpError(400, "tiêu đề sai")
        name = name.decode("ascii").lower()
        if name not in headers:
            headers[name] = value.strip(b" \t").decode("latin-1")
        elif name in ("content-length", "transfer-encoding"):
            raise HttpError(400, f"tiêu đề {name} lặp lại")
    if method not in METHODS:
        raise HttpError(501, "phương thức không hỗ trợ")
    return Request(method, target, version, headers)


class Connection:
    """Một kết nối. idle: số giây im lặng tối đa, cũng là hạn tổng để gửi xong phần đầu; body: hạn tổng cho thân."""

    def __init__(self, sock, idle, body):
        self.sock, self.idle, self.body = sock, idle, body
        self.buffer = b""

    def _within(self, deadline, receive, arg):
        """Một lần nhận, không chờ quá hạn tổng (nếu không, gửi nhỏ giọt từng byte sẽ giữ luồng vô hạn)."""
        if deadline is None:
            return receive(arg)
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError
        if left >= self.idle:
            return receive(arg)
        self.sock.settimeout(left)
        try:
            return receive(arg)
        finally:
            self.sock.settimeout(self.idle)

    def read_head(self):
        """Phần đầu của yêu cầu kế tiếp; None nếu bên gọi đóng hoặc im lặng giữa hai yêu cầu."""
        deadline = None
        while True:
            self.buffer = self.buffer.lstrip(b"\r\n")        # dòng trống thừa sau thân trước đó
            end = self.buffer.find(b"\r\n\r\n")
            if end > MAX_HEAD or (end < 0 and len(self.buffer) > MAX_HEAD):
                raise HttpError(431, "phần đầu yêu cầu quá lớn")
            if end >= 0:
                head, self.buffer = self.buffer[:end], self.buffer[end + 4:]
                return head
            if b"\n\n" in self.buffer:
                raise HttpError(400, "dòng phải kết thúc bằng CRLF")
            if self.buffer and deadline is None:
                deadline = time.monotonic() + self.idle
            try:
                chunk = self._within(deadline, self.sock.recv, 65536)
            except TimeoutError:
                if not self.buffer:
                    return None
                raise HttpError(408, "gửi phần đầu yêu cầu quá thời gian") from None
            if not chunk:
                return None
            self.buffer += chunk

    def read_body(self, n):
        if len(self.buffer) >= n:
            body, self.buffer = self.buffer[:n], self.buffer[n:]
            return body
        body = bytearray(n)
        view = memoryview(body)
        have = len(self.buffer)
        view[:have], self.buffer = self.buffer, b""
        deadline = time.monotonic() + self.body
        while have < n:
            try:
                got = self._within(deadline, self.sock.recv_into, view[have:])
            except TimeoutError:
                raise HttpError(408, "đọc thân yêu cầu quá thời gian") from None
            if not got:
                raise HttpError(400, "thân ngắn hơn Content-Length")
            have += got
        return body

    def send(self, status, data, content_type, close):
        head = (f"HTTP/1.1 {status} {PHRASES[status]}\r\nServer: SynVec\r\nDate: {formatdate(usegmt=True)}\r\n"
                f"Content-Type: {content_type}\r\nContent-Length: {len(data)}\r\n"
                + ("Connection: close\r\n" if close else "") + "\r\n")
        self.sock.sendall(head.encode("latin-1") + data)     # một lần ghi

    def refuse(self, error, unread=0):
        """Trả lỗi khi chưa nhận thân, rồi đọc bỏ phần thân còn lại để bên gửi đọc được mã lỗi.

        Phải đọc bỏ hết: đóng khi còn dữ liệu chưa đọc thì bên gửi bị cắt giữa chừng (broken pipe), mất mã lỗi.
        Không giữ dữ liệu trong bộ nhớ; chỉ chặn theo tổng thời gian (idle)."""
        self.send(*error_reply(error), close=True)
        unread -= len(self.buffer)
        self.buffer = b""
        deadline = time.monotonic() + self.idle
        while unread > 0 and time.monotonic() < deadline:
            chunk = self.sock.recv(min(unread, 1 << 20))
            if not chunk:
                break
            unread -= len(chunk)

    def serve(self, app):
        """Phục vụ lần lượt các yêu cầu của kết nối cho tới khi một bên đóng."""
        while True:
            request = who = None
            started = time.perf_counter()
            try:
                head = self.read_head()
                if head is None:
                    return
                started = time.perf_counter()          # không tính thời gian chờ giữa hai yêu cầu
                request = parse_head(head)
                request.body_length()
                who = app.admit(request)
            except HttpError as e:
                app.observe(request, who, e.status, time.perf_counter() - started)
                self.refuse(e, 0 if request is None else request.length)
                return
            if request.expects_continue and request.length > len(self.buffer):
                self.sock.sendall(b"HTTP/1.1 100 Continue\r\n\r\n")
            try:
                body = self.read_body(request.length)
            except HttpError as e:                     # thân gửi dở: không còn gì đáng đọc bỏ
                app.observe(request, who, e.status, time.perf_counter() - started)
                self.refuse(e)
                return
            status, data, content_type = app.answer(request, who, body)
            app.observe(request, who, status, time.perf_counter() - started)
            self.send(status, data, content_type, close=not request.keep_alive)
            if not request.keep_alive:
                return


def tls_context(cert, key):
    """None nếu không cấu hình TLS. Thiếu hoặc sai tệp thì báo lỗi ngay lúc khởi động."""
    if cert is None:
        if key is not None:
            raise ValueError("có tls_key nhưng thiếu tls_cert")
        return None
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(cert, key)
    return context


class HttpServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    request_queue_size = socket.SOMAXCONN   # mặc định chỉ 5: nhiều agent nối cùng lúc sẽ bị từ chối hoặc chờ lâu
    allow_reuse_address = os.name != "nt"    # trên Windows, SO_REUSEADDR cho tiến trình khác chiếm cổng đang dùng

    def __init__(self, address, app, idle, body, tls=None, max_connections=1024):
        self.app, self.idle, self.body, self.tls = app, idle, body, tls
        self.slots = threading.BoundedSemaphore(max_connections)
        self.turned_away = 0                # chỉ luồng nhận kết nối ghi
        self.handshake_failures = 0
        self.count_lock = threading.Lock()
        super().__init__(address, None)

    @property
    def scheme(self):
        return "http" if self.tls is None else "https"

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self._turn_away(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:                   # không tạo được luồng
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def _turn_away(self, request):
        """Quá số kết nối: báo 503 nếu gửi được ngay (luồng nhận kết nối không được chờ ai), rồi đóng."""
        self.turned_away += 1
        if self.tls is None:
            request.setblocking(False)
            try:
                Connection(request, 0, 0).send(*error_reply(HttpError(503, "máy chủ đang quá nhiều kết nối")),
                                               close=True)
            except OSError:
                pass                            # bên gọi đã đi: không còn ai để báo
        self.shutdown_request(request)

    def finish_request(self, request, client_address):
        """Chạy trong luồng của kết nối, nên bắt tay TLS chậm không chặn việc nhận kết nối khác."""
        try:
            request.settimeout(self.idle)
            request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if self.tls is None:
                Connection(request, self.idle, self.body).serve(self.app)
                return
            try:
                secured = self.tls.wrap_socket(request, server_side=True)
            except OSError:                     # ssl.SSLError cũng là OSError
                with self.count_lock:
                    self.handshake_failures += 1
                return
            with secured:
                Connection(secured, self.idle, self.body).serve(self.app)
                secured.shutdown(socket.SHUT_WR)
        except OSError:
            pass                                # bên gọi đóng, im lặng quá lâu hoặc không bắt tay TLS được
