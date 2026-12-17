"""Chấm điểm 8 bit và chọn ứng viên: một cách trên card (nhân SynBit), một cách trên CPU (NumPy).

Hai cách cho ra CÙNG điểm nguyên: card cộng bằng int32 (đủ cho dim * 127^2), CPU nhân bằng float32 theo từng khúc
chiều đủ ngắn để tổng mỗi khúc < 2^24 (chính xác tuyệt đối, bất kể thứ tự cộng) rồi cộng các khúc bằng int32.
Chọn ứng viên: mọi hàng có điểm >= điểm thứ c (kể cả hoà), nên kết quả không phụ thuộc cách chia đoạn; thứ tự
cuối cùng do (điểm giảm, id tăng) quyết định.

Trên card, cả chuỗi chấm + lọc -> chọn ứng viên -> chấm lại float64 được xếp lệnh một lượt, máy chỉ chờ card một
lần ở cuối rồi chép về đúng các ứng viên (không chép điểm của cả đoạn).
"""
import ctypes as C
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import native, paths, tensor  # noqa: F401  (paths: thêm SynBit vào đường dẫn)
from . import schema as S
from synbit import rust_core
from synbit.backends import Runner
from synbit.cpu_ref import FAULTS, Fault

GROUP = 64                    # số hàng mỗi khối khi tìm điểm lớn nhất và gom ứng viên
MAX_DIM = 4096
# số từ (4 chiều int8) mà tổng tích vẫn < 2^24, tức float32 còn cộng chính xác
EXACT_WORDS = (2 ** 24 - 1) // (4 * 127 ** 2)
LOWEST = -2147483647         # điểm của hàng bị loại (chết hoặc không thoả bộ lọc)
FLOOR = LOWEST + 1           # không điểm thật nào thấp hơn (điểm 8 bit lẫn khoá của chương trình điểm)
PROGRAM_CHUNK = 1 << 17      # chương trình có vòng lặp: chia nhỏ lượt chạy để card không bị hệ điều hành ngắt
MAX_RUNNERS = 32             # số chương trình điểm giữ sẵn trên card
I32_MIN, I32_MAX = -2147483648, 2147483647
CAP = 2048                   # số ứng viên tối đa card trả về cho một câu trong một đoạn
SLOTS = 32            # số đoạn xếp lệnh chung một lần chờ card; giữ vùng kết quả ngoài hạn mức ở mức cố định
# nhân chấm điểm nhận đúng 1, 2, 4, 8, 16 hoặc 32 câu một lượt: lượt m câu dùng cỡ nhỏ nhất đủ chứa. Cỡ 32 chỉ có lợi
# nhờ tensor core (dot4 thì chờ card 10,9 ms so với 4,9 ms của cỡ 16); đo đầu cuối vẫn không hơn rõ nên mặc định trần là 16
WIDTHS = (1, 2, 4, 8, 16, 32)
# từ cỡ này trở lên chấm bằng tensor core (tensor.py, cùng điểm nguyên với nhân dot4): lượt 16 câu 1,85 ms thay vì 2,95 ms,
# lượt 32 câu 1,98 ms thay vì 7,7 ms; cỡ nhỏ hơn nhân dot4 đã chạm giới hạn băng thông đọc mã (1,7-1,9 ms) và nhanh hơn
MMA_MIN_WIDTH = 16
# trần lượt mặc định. Cỡ lượt thật tự chọn theo hàng chờ (batching.py): hàng ngắn lấy nửa trần để hai lượt gối nhau,
# hàng dài lấy cả trần. Đo xen kẽ trần 8 và 16 cố định (results_batch_cap.json, q/s): 12 luồng 935/905, 16 luồng
# 1003/909, 24 luồng 1124/1264, 32 luồng 1064/1320; search_many nhiều câu +22% với 16. Chọn tự động để lấy cả hai mặt.
DEFAULT_BATCH = 16


def width_for(m):
    return next(w for w in WIDTHS if w >= m)


class Scan:
    """Điểm của một lượt quét m câu trên `used` hàng đầu của một đoạn, đang nằm trên card."""

    def __init__(self, buf, pitch, used, m):
        self.buf, self.pitch, self.used, self.m = buf, pitch, used, m
        self.block_max = None               # [m, khối 64 hàng] trên máy, tính một lần khi cần


def score_source(nq, bits=False):
    """Nhân chấm điểm + lọc: nq câu trong một lượt đọc mỗi hàng. v: mã [words, n] (mỗi từ 4 chiều int8, chiều đầu ở
    byte thấp); q: mã câu hỏi [nq, words] gói giống hàng; bounds: [nq, ncols, 2]; điểm câu j ở o[j * n + hàng]
    (LOWEST nếu hàng chết / không thoả bộ lọc câu j). Hàng bị mọi câu loại thì không đọc mã. Điểm câu 0 là giá trị
    trả về (vùng kết quả của lượt chạy chính là o). bits: v và q là chỉ mục 1 bit (pack_bits), điểm = -(số bit
    khác nhau); mọi phần khác giống hệt nên chọn ứng viên dùng lại được."""
    lines = ["def score(t: index, v: i32s, q: i32s, o: i32s, cols: i32s, bounds: i32s, words: i32, n: i32, "
             "ncols: i32) -> i32:"]
    lines += [f"    bad{j} = 0" for j in range(nq)]
    lines += ["    c = 0", "    while c < ncols:", "        x = cols[c * n + t]"]
    for j in range(nq):
        lines += [f"        at = ({j} * ncols + c) * 2", "        if x < bounds[at]:", f"            bad{j} = 1",
                  "        if x > bounds[at + 1]:", f"            bad{j} = 1"]
    lines.append("        c += 1")
    lines += [f"    s{j} = 0" for j in range(nq)]
    lines += ["    i = 0", "    end = words", f"    if {' + '.join(f'bad{j}' for j in range(nq))} == {nq}:",
              "        end = 0", "    while i < end:", "        x = v[i * n + t]"]
    if bits:
        lines += [f"        s{j} -= popcount(x ^ q[{j} * words + i])" for j in range(nq)]
    else:
        lines += [f"        s{j} += dot4(x, q[{j} * words + i])" for j in range(nq)]
    lines.append("        i += 1")
    for j in range(nq):
        lines += [f"    if bad{j} == 1:", f"        s{j} = {LOWEST}"]
    lines += [f"    o[{j} * n + t] = s{j}" for j in range(1, nq)]
    lines.append("    return s0")
    return "\n".join(lines) + "\n"


GMAX = f"""def gmax(g: index, sc: i32s, blocks: i32, used: i32, pitch: i32) -> i32:
    base = (g // blocks) * pitch
    first = (g % blocks) * {GROUP}
    last = min(first + {GROUP}, used)
    m = sc[base + first]
    i = first + 1
    while i < last:
        x = sc[base + i]
        if x > m:
            m = x
        i += 1
    return m
"""
# Chọn ứng viên ngay trên card, một nhóm 256 luồng cho mỗi câu (không chờ máy giữa chừng):
#   1. tìm a = điểm lớn nhất thứ c giữa các khối 64 hàng. Có ít nhất c hàng >= a, nên mọi hàng >= a chắc chắn chứa
#      c hàng tốt nhất (kể cả hoà). Máy tự xếp lại và cắt đúng c, nên dư vài hàng không đổi kết quả (đo 1 triệu vector,
#      c = 800: khoảng 820 hàng).
#   2. chỉ khi quá cap hàng (dữ liệu dồn cụm): tìm đúng điểm của hàng thứ c rồi đếm lại.
#   3. ghi mọi hàng >= a: res[j] = số hàng, hàng thứ i của câu j ở res[m + (i * m + j) * 2], điểm ở ô kế bên. Vẫn quá
#      cap (quá nhiều hàng bằng điểm) thì chỉ ghi số hàng, máy chuyển sang đường dự phòng.
# Luồng lane xét các khối lane, lane + 256, ... nên hàng tốt nằm dồn một chỗ vẫn chia việc khá đều.
def _count_rows(mark, pad):
    """Mã đếm số hàng có điểm >= mark: n của luồng, total cả nhóm (cần barrier trước khi ghi đè sh)."""
    code = f"""n = 0
g = lane
while g < blocks:
    if gm[base + g] >= {mark}:
        i = g * {GROUP}
        last = min(i + {GROUP}, used)
        while i < last:
            if sc[j * pitch + i] >= {mark}:
                n += 1
            i += 1
    g += 256
sh[lane] = n
barrier()
total = 0
i = 0
while i < 256:
    total += sh[i]
    i += 1
"""
    return "".join(pad + line + "\n" for line in code.splitlines())


SELECT = f"""def select(t: index, gm: i32s, sc: i32s, want: i32s, res: i32s, m: i32, blocks: i32, used: i32, pitch: i32, cap: i32) -> None:
    sh: i32s = shared(256)
    j = t // 256
    lane = t % 256
    c = want[j]
    base = j * blocks
    hi = {LOWEST}
    lo = {I32_MAX}
    n = 0
    g = lane
    while g < blocks:
        x = gm[base + g]
        if x > {LOWEST}:
            n += 1
            if x > hi:
                hi = x
            if x < lo:
                lo = x
        g += 256
    sh[lane] = hi
    barrier()
    i = 0
    while i < 256:
        if sh[i] > hi:
            hi = sh[i]
        i += 1
    barrier()
    sh[lane] = lo
    barrier()
    i = 0
    while i < 256:
        if sh[i] < lo:
            lo = sh[i]
        i += 1
    barrier()
    sh[lane] = n
    barrier()
    eligible = 0
    i = 0
    while i < 256:
        eligible += sh[i]
        i += 1
    barrier()
    if eligible == 0:
        if lane == 0:
            res[j] = 0
        return
    a = {FLOOR}
    if eligible >= c:
        a = lo
        b = hi
        while a < b:
            mid = (a | b) - ((a ^ b) >> 1)
            n = 0
            g = lane
            while g < blocks:
                if gm[base + g] >= mid:
                    n += 1
                g += 256
            sh[lane] = n
            barrier()
            total = 0
            i = 0
            while i < 256:
                total += sh[i]
                i += 1
            barrier()
            if total >= c:
                a = mid
            else:
                b = mid - 1
{_count_rows("a", "    ")}    barrier()
    if total > cap:
        b = hi
        while a < b:
            mid = (a | b) - ((a ^ b) >> 1)
{_count_rows("mid", "            ")}            barrier()
            if total >= c:
                a = mid
            else:
                b = mid - 1
{_count_rows("a", "        ")}        barrier()
    to = 0
    i = 0
    while i < lane:
        to += sh[i]
        i += 1
    if lane == 0:
        res[j] = total
    if total > cap:
        return
    g = lane
    while g < blocks:
        if gm[base + g] >= a:
            i = g * {GROUP}
            last = min(i + {GROUP}, used)
            while i < last:
                x = sc[j * pitch + i]
                if x >= a:
                    at = m + (to * m + j) * 2
                    res[at] = i
                    res[at + 1] = x
                    to += 1
                i += 1
        g += 256
"""
# Chấm lại float64 của các ứng viên, vector float32 nằm trên card. SynBit chưa có số 64 bit nên viết thẳng bằng PTX:
# cộng lần lượt theo chiều, có .rn nên trình dịch không được gộp hay đổi thứ tự: giống từng bit với exact_dot trên CPU.
# Luồng i * m + j chấm ứng viên thứ i của câu j (theo bảng res của nhân select). Chỉ số hàng ngoài [0, used) báo lỗi.
_EXACT_TEMPLATE = """
.version 6.0
.target sm_50
.address_size 64
.visible .entry exact(
    .param .u64 p_vec, .param .u64 p_q, .param .u64 p_res, .param .u64 p_out, .param .u64 p_status,
    .param .u32 p_used, .param .u32 p_dim, .param .u32 p_m, .param .u32 p_cap)
{
    .reg .u32 %r<16>;
    .reg .u64 %a<8>;
    .reg .f64 %d<12>;
    .reg .f32 %f<9>;
    .reg .pred %p0;
    mov.u32 %r0, %ntid.x;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r0, %r1, %r0, %r2;
    ld.param.u32 %r3, [p_m];
    ld.param.u32 %r4, [p_cap];
    mul.lo.u32 %r5, %r3, %r4;
    setp.ge.u32 %p0, %r0, %r5;
    @%p0 bra DONE;
    div.u32 %r6, %r0, %r3;
    rem.u32 %r7, %r0, %r3;
    ld.param.u64 %a0, [p_res];
    mul.wide.u32 %a1, %r7, 4;
    add.u64 %a1, %a0, %a1;
    ld.global.s32 %r8, [%a1];
    setp.gt.s32 %p0, %r8, %r4;
    @%p0 bra DONE;
    setp.ge.s32 %p0, %r6, %r8;
    @%p0 bra DONE;
    shl.b32 %r9, %r0, 1;
    add.u32 %r9, %r9, %r3;
    mul.wide.u32 %a1, %r9, 4;
    add.u64 %a1, %a0, %a1;
    ld.global.u32 %r10, [%a1];
    ld.param.u32 %r11, [p_used];
    setp.ge.u32 %p0, %r10, %r11;
    @%p0 bra BAD;
    ld.param.u32 %r12, [p_dim];
    mul.wide.u32 %a2, %r10, %r12;
    shl.b64 %a2, %a2, 2;
    ld.param.u64 %a3, [p_vec];
    add.u64 %a2, %a2, %a3;
    mul.lo.u32 %r13, %r7, %r12;
    mul.wide.u32 %a4, %r13, 8;
    ld.param.u64 %a5, [p_q];
    add.u64 %a4, %a4, %a5;
    ld.global.f32 %f8, [%a2];
    cvt.f64.f32 %d1, %f8;
    ld.global.f64 %d2, [%a4];
    mul.rn.f64 %d0, %d1, %d2;
    add.u64 %a2, %a2, 4;
    add.u64 %a4, %a4, 8;
    mov.u32 %r14, 1;
BLOCK:
    add.u32 %r15, %r14, @U@;
    setp.gt.u32 %p0, %r15, %r12;
    @%p0 bra TAIL;
@LOADS@@STEPS@    add.u64 %a2, %a2, @U4@;
    add.u64 %a4, %a4, @U8@;
    mov.u32 %r14, %r15;
    bra BLOCK;
TAIL:
    setp.ge.u32 %p0, %r14, %r12;
    @%p0 bra STORE;
    ld.global.f32 %f8, [%a2];
    cvt.f64.f32 %d1, %f8;
    ld.global.f64 %d2, [%a4];
    mul.rn.f64 %d1, %d1, %d2;
    add.rn.f64 %d0, %d0, %d1;
    add.u64 %a2, %a2, 4;
    add.u64 %a4, %a4, 8;
    add.u32 %r14, %r14, 1;
    bra TAIL;
STORE:
    ld.param.u64 %a6, [p_out];
    mul.wide.u32 %a7, %r0, 8;
    add.u64 %a6, %a6, %a7;
    st.global.f64 [%a6], %d0;
    bra DONE;
BAD:
    ld.param.u64 %a6, [p_status];
    atom.global.max.u32 %r15, [%a6], 1;
DONE:
    ret;
}
"""
EXACT_UNROLL = 8      # số chiều đọc trước mỗi vòng: các lần đọc không phụ thuộc nhau nên card đọc song song, phép cộng vẫn tuần tự


def _exact_source(unroll):
    loads = "".join(f"    ld.global.f32 %f{k}, [%a2+{4 * k}];\n    ld.global.f64 %d{k + 2}, [%a4+{8 * k}];\n"
                    for k in range(unroll))
    steps = "".join(f"    cvt.f64.f32 %d1, %f{k};\n    mul.rn.f64 %d1, %d1, %d{k + 2};\n    add.rn.f64 %d0, %d0, %d1;\n"
                    for k in range(unroll))
    return (_EXACT_TEMPLATE.replace("@LOADS@", loads).replace("@STEPS@", steps).replace("@U4@", str(4 * unroll))
            .replace("@U8@", str(8 * unroll)).replace("@U@", str(unroll)))


EXACT_PTX = _exact_source(EXACT_UNROLL)
GATHER = f"""def gather(t: index, sc: i32s, which: i32s, gid: i32s, used: i32, per_query: i32, pitch: i32) -> i32:
    slot = t // {GROUP}
    g = gid[slot]
    if g < 0:
        return {LOWEST}
    i = g * {GROUP} + t % {GROUP}
    if i >= used:
        return {LOWEST}
    return sc[which[slot // per_query] * pitch + i]
"""
COPY = """def copy(t: index, src: u32s, dst: u32s, pitch: i32, first: i32, count: i32) -> None:
    col = t // count
    row = t % count
    dst[col * pitch + first + row] = src[t]
"""
SCATTER = """def scatter(t: index, dst: i32s, at: i32s, val: i32s) -> None:
    dst[at[t]] = val[t]
"""
# Phần bộ lọc mà biên min-max không diễn tả được (in, not, or): mã hậu tố của schema.compile_filter, chạy cho từng
# hàng còn điểm. Chồng đúng/sai nằm trong các bit của một số nguyên. Hàng không thoả bị đặt LOWEST tại chỗ.
FILTER = f"""def keep(t: index, sc: i32s, cols: i32s, code: i32s, offset: i32, pitch: i32, count: i32) -> None:
    if sc[offset + t] == {LOWEST}:
        return
    stack = 0
    i = 0
    while i < count:
        op = code[i]
        if op == {S.OP_RANGE}:
            x = cols[code[i + 1] * pitch + t]
            hit = 0
            if x >= code[i + 2]:
                if x <= code[i + 3]:
                    hit = 1
            stack = (stack << 1) | hit
            i += 4
        elif op == {S.OP_IN}:
            row = code[i + 1]
            width = code[i + 2]
            base = i + 4
            stop = base + code[i + 3]
            hit = 0
            w = 0
            while w < width:
                x = cols[(row + w) * pitch + t]
                lo = base
                hi = stop
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if code[mid] < x:
                        lo = mid + 1
                    else:
                        hi = mid
                if lo < stop:
                    if code[lo] == x:
                        hit = 1
                w += 1
            stack = (stack << 1) | hit
            i = stop
        elif op == {S.OP_AND}:
            top = stack & 1
            stack = (stack >> 1) & (top | -2)
            i += 1
        elif op == {S.OP_OR}:
            top = stack & 1
            stack = (stack >> 1) | top
            i += 1
        elif op == {S.OP_NOT}:
            stack = stack ^ 1
            i += 1
        else:
            stack = stack << 1
            if op == {S.OP_TRUE}:
                stack = stack | 1
            i += 1
    if (stack & 1) == 0:
        sc[offset + t] = {LOWEST}
"""
# Điểm f32 của chương trình điểm (đọc nguyên bit) -> khoá int32 cùng thứ tự, để chọn ứng viên bằng đúng các nhân cũ.
KEYS = f"""def keys(t: index, value: i32s, sc: i32s, offset: i32) -> None:
    if sc[offset + t] == {LOWEST}:
        return
    b = value[t]
    if (b & 2147483647) > 2139095040:
        b = {LOWEST}
    elif b == -2147483647 - 1:
        b = 0
    elif b < 0:
        b = b ^ 2147483647
    sc[offset + t] = b
"""


def quantize(x, scale):
    return np.clip(np.rint(np.asarray(x, np.float32) * np.float32(127.0 / scale)), -127, 127).astype(np.int8)


def pack_rows(x, scale, words):
    """[m, dim] float32 -> [words, m] uint32 (cột trước; byte thấp nhất là chiều đầu)."""
    raw = np.zeros((len(x), words * 4), np.int8)
    raw[:, :x.shape[1]] = quantize(x, scale)
    return np.ascontiguousarray(raw.view(np.uint32).T)


def query_code(q, scale, words):
    raw = np.zeros(words * 4, np.int8)
    raw[:len(q)] = quantize(q, scale)
    return raw.astype(np.int32)


def pack_bits(codes):
    """[words, n] mã 8 bit -> [ceil(words / 8), n] chỉ mục 1 bit: mỗi chiều một bit (mã > 0), chiều d nằm ở bit
    d % 32 của từ d // 32."""
    words, n = codes.shape
    out = np.zeros((-(-words // 8), n), np.uint32)
    for w in range(words):
        x = codes[w]
        nonzero = ((x & 0x7F7F7F7F) + 0x7F7F7F7F) | x             # bit cao của mỗi byte khác 0
        positive = (nonzero & ~x & 0x80808080) >> 7               # khác 0 và không âm: bit 0, 8, 16, 24
        out[w // 8] |= ((positive * 0x00204081) >> 21 & 15) << (4 * (w % 8))     # dồn 4 bit đó lại
    return out


def query_bits(qcode):
    """Mã 1 bit của một câu hỏi từ mã 8 bit của nó (int32[4 * words])."""
    dims = np.zeros(-(-len(qcode) // 32) * 32, bool)                # đệm cho đủ từ 32 bit (như pack_bits: chiều thừa = 0)
    dims[:len(qcode)] = qcode.astype(np.int8) > 0
    return np.packbits(dims, bitorder="little").view("<u4").astype(np.uint32)   # chiều d: bit d % 32 của từ d // 32


def cpu_hamming(bits, used, queries, chunk=4096):
    """-(số bit khác nhau) của nhiều câu trên `used` hàng đầu; giống hệt nhân trên card. bits: [bwords, cap] uint32;
    queries: [m, bwords] uint32. Trả về [m, used]."""
    queries = np.ascontiguousarray(queries, np.uint32)
    out = np.empty((len(queries), used), np.int32)
    lib = native.load()

    def block(lo):
        hi = min(used, lo + chunk)
        if lib is not None:
            native.scan(lib, bits, queries, out, lo, hi, True)
            return
        for j, q in enumerate(queries):
            out[j, lo:hi] = -np.bitwise_count(bits[:, lo:hi] ^ q[:, None]).sum(axis=0, dtype=np.int32)

    list(_POOL.map(block, range(0, used, chunk)))
    return out


def best(scores, c):
    """Mọi vị trí có điểm >= điểm thứ c (bỏ LOWEST), tăng dần."""
    live = np.flatnonzero(scores > LOWEST)
    if len(live) > c:
        thr = np.partition(scores[live], len(live) - c)[len(live) - c]
        live = live[scores[live] >= thr]
    return live


def pick(scores, ids, c):
    """Như best, xếp theo (điểm giảm, id tăng)."""
    live = best(scores, c)
    return live[np.lexsort((ids[live], -scores[live].astype(np.int64)))]


def cpu_scores(codes, used, qcodes, chunk=4096):
    """Điểm int8 của nhiều câu trên CPU, giống hệt card. codes: [words, cap] uint32 (cột trước); qcodes: [m, 4 * words].
    Trả về [m, used]. Dùng đoạn mã máy nếu đã dựng (native/), không thì NumPy."""
    lib = native.load()
    if lib is None:
        return numpy_scores(codes, used, qcodes, chunk)
    packed = pack_codes(qcodes)
    out = np.empty((len(qcodes), used), np.int32)
    list(_POOL.map(lambda lo: native.scan(lib, codes, packed, out, lo, min(used, lo + chunk), False),
                   range(0, used, chunk)))
    return out


def numpy_scores(codes, used, qcodes, chunk=4096):
    """Đường NumPy của cpu_scores. Không chuyển vị: xem mỗi khối là [words, hàng, 4 byte] rồi cộng 4 tích ma trận
    float32, mỗi lần tối đa EXACT_WORDS từ (chính xác vì tổng < 2^24). Các khối chạy song song trên mọi lõi (NumPy
    nhả khoá GIL khi đổi kiểu và nhân)."""
    words, m = codes.shape[0], len(qcodes)
    qb = qcodes.astype(np.float32).reshape(m, words, 4)
    out = np.empty((m, used), np.int32)

    def block(lo):
        hi = min(used, lo + chunk)
        raw = codes[:, lo:hi].view(np.int8).reshape(words, hi - lo, 4)
        total = np.zeros((m, hi - lo), np.int32)
        for first in range(0, words, EXACT_WORDS):
            span = slice(first, first + EXACT_WORDS)
            part = np.zeros((m, hi - lo), np.float32)
            for b in range(4):
                part += qb[:, span, b] @ raw[span, :, b].astype(np.float32)
            total += part.astype(np.int32)
        out[:, lo:hi] = total

    list(_POOL.map(block, range(0, used, chunk)))
    return out


_POOL = ThreadPoolExecutor(os.cpu_count() or 1, thread_name_prefix="synvec-cpu")   # luồng chỉ tạo khi cần


def pack_codes(qcodes):
    """Mã 8 bit int32[m, 4 * words] -> uint32[m, words], gói như mã của hàng."""
    return np.ascontiguousarray(qcodes.astype(np.int8)).view(np.uint32).reshape(len(qcodes), qcodes.shape[1] // 4)


def cpu_candidates(codes, used, queries, cols, bounds, c, bits=False, drop=None):
    """Với mỗi câu j: (vị trí, điểm) của mọi hàng thoả bounds[j] có điểm >= điểm thứ c[j], vị trí tăng dần. Đoạn mã
    máy chấm, lọc và chọn trong một lượt đọc; không có nó thì NumPy dựng mảng điểm rồi chọn, kết quả y hệt.
    queries: mã 8 bit int32[m, 4 * words]; bits: codes là chỉ mục 1 bit và queries là uint32[m, bwords]; drop: None,
    hoặc cho mỗi câu None / mảng bool[used] các hàng phải bỏ thêm ngoài bounds."""
    lib = native.load()
    if native.can_select(lib):
        packed = np.ascontiguousarray(queries, np.uint32) if bits else pack_codes(queries)
        return native.select(lib, codes, packed, used, cols, np.stack(bounds), c, bits, drop, _POOL.map)
    out = []
    scores = (cpu_hamming if bits else cpu_scores)(codes, used, queries)
    for row, limits, most, skip in zip(scores, bounds, c, drop or [None] * len(scores)):
        cpu_keep(row, cols, used, limits)
        if skip is not None:
            row[skip] = LOWEST
        pos = best(row, most)
        out.append((pos, row[pos]))
    return out


def cpu_keep(scores, cols, used, bounds):
    """Đặt LOWEST cho hàng không thoả. cols: [ncols, cap] int32; bounds: [ncols, 2]."""
    bad = np.zeros(used, bool)
    for c, (lo, hi) in enumerate(bounds):
        if lo > I32_MIN or hi < I32_MAX:
            x = cols[c, :used]
            bad |= (x < lo) | (x > hi)
    scores[bad] = LOWEST
    return scores


class GpuKernels:
    """Các nhân dùng chung cho mọi đoạn trên một card. Gọi dưới khoá card.

    Đường tìm chính: begin(); scores(wait=False) + queue() cho mỗi đoạn (chỉ xếp lệnh); finish() chờ card một lần và
    kiểm lỗi; fetch() chép về đúng các ứng viên. scores() + candidates() là đường dự phòng (hoà quá nhiều, k quá
    lớn)."""

    def __init__(self, gpu, max_batch):
        self.gpu = gpu
        self.score = {w: Runner(gpu, rust_core.compile_source(score_source(w)))
                      for w in WIDTHS if w <= width_for(max_batch)}
        self.hamming = {w: Runner(gpu, rust_core.compile_source(score_source(w, bits=True))) for w in self.score}
        self.gmax, self.select, self.gather, self.copy, self.scatter, self.keep, self.keys = (
            Runner(gpu, rust_core.compile_source(src)) for src in (GMAX, SELECT, GATHER, COPY, SCATTER, FILTER, KEYS))
        self.programs = {}                  # khoá chương trình điểm -> Runner, theo thứ tự dùng gần nhất
        self.exact = gpu.load_ptx(EXACT_PTX, "exact")
        # tensor core cần sm_80 trở lên; SYNVEC_TENSOR=0 buộc dùng nhân dot4 (để so sánh / gỡ lỗi)
        self.mma = {}
        if int(gpu.arch.removeprefix("compute_")) >= tensor.MIN_ARCH and os.environ.get("SYNVEC_TENSOR", "1") != "0":
            self.mma = {w: gpu.load_ptx(tensor.source(w), f"mmascore{w}") for w in self.score if w >= MMA_MIN_WIDTH}
        # một ô trạng thái chung: xếp nhiều nhân nối nhau rồi chỉ kiểm lỗi một lần
        self.status = gpu.alloc(4)
        for r in self._runners():
            r.status.free()
            r.status = self.status
        self.bufs, self.sent = {}, {}

    def _runners(self):
        return (*self.score.values(), *self.hamming.values(), self.gmax, self.select, self.gather, self.copy, self.scatter,
                self.keep, self.keys, *self.programs.values())

    def program_runner(self, program):
        """Nhân của một chương trình điểm, nạp một lần; chỉ giữ MAX_RUNNERS chương trình dùng gần nhất."""
        runner = self.programs.pop(program.key, None)
        if runner is None:
            runner = Runner(self.gpu, program.over_scores)
            runner.status.free()
            runner.status = self.status
            if len(self.programs) >= MAX_RUNNERS:
                old = self.programs.pop(next(iter(self.programs)))
                old.status = None                   # vùng trạng thái dùng chung, không được giải phóng cùng nhân
                old.close()
        self.programs[program.key] = runner
        return runner

    def _narrow(self, d_out, size, d_cols, ncols, pitch, used, offset, post):
        """Xếp lệnh cho phần lọc và chấm riêng của một câu sau lượt chấm chung: (mã lọc | None, các hàng bị loại |
        None, Rank | None)."""
        code, excluded, rank = post
        cols = (d_cols, ncols * pitch)
        if code is not None:
            buf, count = self._send("code", code)
            self.keep.launch(used, self._buf("unused", 4 * used), [offset, pitch, count],
                             [(d_out, size), cols, (buf, count)])
        if excluded is not None and len(excluded):
            self.scatter_i32(d_out, size, excluded + offset, np.full(len(excluded), LOWEST, np.int32), wait=False)
        if rank is not None:
            tmp = self._buf("program", 4 * used)
            self.program_runner(rank.program).launch(used, tmp, [offset, pitch, rank.factor, *rank.args],
                                                     [(d_out, size), cols],
                                                     chunk=PROGRAM_CHUNK if rank.program.loops else None)
            self.keys.launch(used, self._buf("unused", 4 * used), [offset], [(tmp, used), (d_out, size)])

    def _buf(self, name, nbytes):
        """Vùng nhớ card dùng lại theo tên, chỉ cấp lại khi cần lớn hơn."""
        buf = self.bufs.get(name)
        if buf is None or buf.nbytes < nbytes:
            if buf is not None:
                buf.free()
                del self.bufs[name]
                self.sent.pop(name, None)
            buf = self.bufs[name] = self.gpu.alloc(nbytes)
        return buf

    def _send(self, name, values, dtype=np.int32):
        """Chép tham số lên, xếp sau các lệnh đang chờ (không đợi card). Trả (vùng nhớ, số phần tử)."""
        values = np.ascontiguousarray(values, dtype).ravel()
        buf, data = self._buf(name, values.nbytes), values.tobytes()
        if self.sent.get(name) != (buf, data):         # cùng tham số cho nhiều đoạn: chép một lần (nội dung vẫn còn trên card)
            buf.upload_in_order(values)
            self.sent[name] = (buf, data)
        return buf, len(values)

    def run(self, runner, count, scalars, arrays, out=None, wait=True):
        """wait=False: chỉ xếp lệnh (giữa begin() và finish()), lỗi kiểm một lần ở finish()."""
        out = out or self._buf("unused", 4 * count)       # luồng nào cũng ghi một ô kết quả: phải đủ 4 * count byte
        if wait:
            self.begin()
        runner.launch(count, out, scalars, arrays)
        if wait:
            self.finish()

    def begin(self):
        self.status.zero()

    def finish(self):
        """Chờ mọi lệnh đã xếp và báo lỗi nếu có nhân nào gặp lỗi."""
        self.gpu.sync()
        code = int(self.status.download(1, np.int32)[0])
        if code:
            raise Fault(FAULTS.get(code, f"fault {code}"))

    def upload_at(self, dst, pitch, first, block, wait=True):
        """Chép block [rows_kind, m] uint32 vào dst ở cột first..first+m (bước pitch)."""
        block = np.ascontiguousarray(block, np.uint32)
        kinds, m = block.shape
        if not block.size:
            return
        src = self._buf("copy", max(block.nbytes, 1 << 20)).upload_in_order(block.ravel())
        self.run(self.copy, block.size, [pitch, first, m], [(src, block.size), (dst, kinds * pitch)], wait=wait)

    def scatter_i32(self, dst, size, at, val, wait=True):
        if not len(at):
            return
        self.run(self.scatter, len(at), [], [(dst, size), self._send("at", at), self._send("val", val)], wait=wait)

    def scores(self, d_codes, d_cols, pitch, used, qcodes, bounds, d_out=None, wait=True, bits=False, posts=None):
        """Điểm int8 + lọc cho `used` hàng đầu của m câu trong một lượt quét, để lại trên card ở d_out (mặc định:
        vùng chung), câu j bắt đầu ở ô j * pitch. qcodes: int32[m, 4 * words] (mỗi chiều một số); bounds: m bộ
        [ncols, 2]. wait=False: chỉ xếp lệnh, lỗi kiểm ở finish(). bits: d_codes là chỉ mục 1 bit và qcodes là
        uint32[m, bwords]. posts: với mỗi câu, None hoặc phần lọc / chấm riêng của nó (xem _narrow)."""
        if bits:
            packed = np.ascontiguousarray(qcodes, np.uint32).view(np.int32)
        else:
            packed = np.ascontiguousarray(qcodes.astype(np.int8)).view(np.int32)
        m, words = packed.shape
        w = width_for(m)
        if d_out is None:
            d_out = self._buf("scores", 4 * w * pitch)
        queries = self._send("q", np.concatenate((packed, np.repeat(packed[:1], w - m, 0))))    # đệm bằng câu đầu
        bounds = np.stack((*bounds, *([bounds[0]] * (w - m))))
        ncols = bounds.shape[1]
        if wait:
            self.begin()
        if w in self.mma and not bits:
            self._mma(w, d_codes, d_cols, d_out, queries, self._send("bounds", bounds), words, pitch, used, ncols)
        else:
            (self.hamming if bits else self.score)[w].launch(used, d_out, [words, pitch, ncols],
                                 [(d_codes, words * pitch), queries, (d_out, (w - 1) * pitch + used),
                                  (d_cols, ncols * pitch), self._send("bounds", bounds)])
        for j, post in enumerate(posts or ()):
            if post is not None:
                self._narrow(d_out, (w - 1) * pitch + used, d_cols, ncols, pitch, used, j * pitch, post)
        if wait:
            self.finish()
        return Scan(d_out, pitch, used, m)

    def _mma(self, w, d_codes, d_cols, d_out, queries, bounds, words, pitch, used, ncols):
        """Chấm điểm bằng tensor core: mỗi warp 16 hàng. Độ dài các vùng nhớ truyền vào để nhân tự kiểm (tensor.py)."""
        if not used:
            return
        sizes = (words * pitch, queries[1], (w - 1) * pitch + used, ncols * pitch, bounds[1])
        self.gpu.launch(self.mma[w], -(-used // 16) * 32,
                        [d_codes, queries[0], d_out, d_cols, bounds[0], self.status, *map(C.c_uint64, sizes),
                         *map(C.c_uint32, (words, pitch, ncols, used))])

    def queue(self, slot, scan, wants, d_vec=None, dim=0, q64=None):
        """Xếp lệnh chọn ứng viên cho một lượt quét (và chấm lại float64 nếu có d_vec). Kết quả nằm ở vùng `slot`,
        đọc bằng fetch() sau finish()."""
        m, used = scan.m, scan.used
        blocks = -(-used // GROUP)
        scores = (scan.buf, (m - 1) * scan.pitch + used)
        gm = self._buf(f"gm{slot}", 4 * m * blocks)
        self.gmax.launch(m * blocks, gm, [blocks, used, scan.pitch], [scores])
        size = m * (1 + 2 * CAP)
        res = self._buf(f"res{slot}", 4 * size)
        # nhân nào cũng ghi một ô kết quả cho mỗi luồng (kể cả khi không trả gì): vùng này phải đủ 4 byte * số luồng
        self.select.launch(256 * m, self._buf("unused", 4 * 256 * m), [m, blocks, used, scan.pitch, CAP],
                           [(gm, m * blocks), scores, self._send("want", wants), (res, size)])
        if d_vec is not None:
            out = self._buf(f"exact{slot}", 8 * m * CAP)
            query = self._send("q64", q64, np.float64)[0]
            self.gpu.launch(self.exact, m * CAP,
                            [d_vec, query, res, out, self.status, *map(C.c_uint32, (used, dim, m, CAP))])

    def rerank_rows(self, d_vec, dim, used, rows, q64):
        """Điểm float64 của các hàng đã chỉ định: rows[j] là vị trí cần chấm cho câu j. Cùng nhân chấm lại của đường
        chính xác (giống từng bit), bảng hàng do máy lập thay cho nhân chọn. Trả danh sách mảng theo câu."""
        m, cap = len(rows), max(map(len, rows))
        if not cap:
            return [np.empty(0) for _ in rows]
        table = np.zeros(m + 2 * m * cap, np.int32)      # [số hàng mỗi câu], rồi (vị trí, điểm 8 bit) theo [hàng][câu]
        for j, pos in enumerate(rows):
            table[j] = len(pos)
            table[m + 2 * j:m + 2 * j + 2 * m * len(pos):2 * m] = pos
        self.begin()
        res = self._send("list", table)[0]
        query = self._send("q64", q64, np.float64)[0]
        out = self._buf("list_out", 8 * m * cap)
        self.gpu.launch(self.exact, m * cap,
                        [d_vec, query, res, out, self.status, *map(C.c_uint32, (used, dim, m, cap))])
        self.finish()
        scores = out.download(m * cap, np.float64).reshape(cap, m)
        return [scores[:len(pos), j].copy() for j, pos in enumerate(rows)]

    def fetch(self, slot, m, expect, exact):
        """Cho mỗi câu: (vị trí, điểm int8, điểm float64 hoặc None) của lượt đã xếp ở `slot`, chưa xếp thứ tự.
        expect: số hàng thường gặp (chép một lần). Trả None nếu có câu nhiều ứng viên hơn CAP (hoà quá nhiều)."""
        res = self.bufs[f"res{slot}"]
        expect = min(expect, CAP)
        head = res.download(m + 2 * m * expect, np.int32).copy()
        totals = head[:m].tolist()
        most = max(totals)
        if most > CAP:
            return None
        if most > expect:
            head = res.download(m + 2 * m * most, np.int32).copy()
        table = head[m:].reshape(-1, m, 2)
        scores = None
        if exact:
            scores = np.empty((0, m))
            if most:
                scores = self.bufs[f"exact{slot}"].download(m * most, np.float64).copy().reshape(most, m)
        return [(table[:n, j, 0].astype(np.int64), table[:n, j, 1].copy(),
                 None if scores is None else scores[:n, j].copy()) for j, n in enumerate(totals)]

    def candidates(self, scan, rows, cs):
        """Đường dự phòng. Cho mỗi câu rows[i] của lượt quét: (vị trí, điểm) các hàng thuộc những khối 64 hàng có thể
        chứa cs[i] hàng tốt nhất (bỏ LOWEST). Khối được chọn khi điểm lớn nhất của khối >= điểm lớn nhất thứ c giữa
        các khối; người gọi tự lọc tiếp."""
        used, pitch = scan.used, scan.pitch
        blocks = -(-used // GROUP)
        scores = (scan.buf, (scan.m - 1) * pitch + used)
        if scan.block_max is None:
            out = self._buf("gmax", 4 * scan.m * blocks)
            self.run(self.gmax, scan.m * blocks, [blocks, used, pitch], [scores], out)
            scan.block_max = out.download(scan.m * blocks, np.int32).reshape(scan.m, blocks).copy()
        chosen = []
        for row, c in zip(rows, cs):
            gmax = scan.block_max[row]
            live = np.flatnonzero(gmax > LOWEST)
            if len(live) > c:
                thr = np.partition(gmax[live], len(live) - c)[len(live) - c]
                live = live[gmax[live] >= thr]
            chosen.append(live)
        per_query = max(len(g) for g in chosen)
        if not per_query:
            return [(np.empty(0, np.int64), np.empty(0, np.int32)) for _ in rows]
        table = np.full((len(rows), per_query), -1, np.int32)
        for line, g in zip(table, chosen):
            line[:len(g)] = g
        count = table.size * GROUP
        out = self._buf("cand", 4 * count)
        self.run(self.gather, count, [used, per_query, pitch],
                 [scores, self._send("which", rows), self._send("gid", table)], out)
        vals = out.download(count, np.int32).reshape(len(rows), -1).copy()
        result = []
        for line, g in zip(vals, chosen):
            pos = (g[:, None].astype(np.int64) * GROUP + np.arange(GROUP)).ravel()
            val = line[:len(pos)]
            keep = (pos < used) & (val > LOWEST)
            result.append((pos[keep], val[keep]))
        return result

    def close(self):
        for r in self._runners():
            r.close()
        self.programs = {}
        self.gpu.unload(self.exact)
        for fn in self.mma.values():
            self.gpu.unload(fn)
        self.mma = {}
        self.status.free()
        for buf in self.bufs.values():
            buf.free()
        self.bufs = {}


def log(*parts):
    print("[synvec]", *parts, file=sys.stderr, flush=True)
