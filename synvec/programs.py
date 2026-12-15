"""Chương trình điểm: người quản trị đăng ký một hàm Python (tập con SynBit), người hỏi gọi theo tên kèm tham số.

    def score(sim: f32, gia: i32, ngay: i32, tran: i32, moi: i32, thuong: f32) -> f32:
        if gia > tran:
            return SKIP                          # loại hàng này
        return sim + thuong * f32(ngay >= moi)

Hàm cuối trong mã nguồn là hàm chấm điểm, các hàm đứng trước là hàm phụ. Tham số gắn theo tên:
  sim          độ giống của hàng với câu hỏi (f32);
  tên một cột  giá trị cột của hàng (i32; cột chữ là số thứ tự nhãn, 0 = không có);
  tên khác     do người hỏi truyền trong `args` (i32 hoặc f32; truyền chuỗi vào tham số i32 = số thứ tự nhãn đó).
Kết quả lớn hơn là tốt hơn; SKIP, NaN hoặc vô cực thì hàng bị loại (kết quả JSON không có Infinity).

Chỉ trình dịch SynBit đọc mã nguồn (không exec): không gọi được gì ngoài tập con đó, không mảng, mỗi hàng tối đa
BUDGET lần lặp. Cùng một chương trình chạy trên card (mọi hàng) và trên CPU cho kết quả giống từng bit.

Tìm hai vòng như thường: vòng 1 tính chương trình trên mọi hàng với sim ước lượng từ mã 8 bit, lấy các hàng điểm
cao nhất; vòng 2 tính lại với sim chính xác. Vì vậy ngưỡng đặt trên sim bên trong chương trình áp vào số ước lượng ở
vòng 1; muốn ngưỡng chính xác thì dùng min_score.
"""
import ast
import hashlib
import textwrap

import numpy as np

from . import paths  # noqa: F401  (thêm SynBit vào đường dẫn)
from synbit import rust_core
from synbit.cpu_ref import Fault

from .errors import BadRequest

BUDGET = 10_000                     # số lần nhảy ngược tối đa cho mỗi hàng
MAX_SOURCE = 20_000                 # ký tự
MAX_ARGS = 12                       # nhân SynBit nhận tối đa 16 số, phần còn lại SynVec dùng
SIM, SKIP, RESERVED = "sim", "SKIP", "synvec_"
LOWEST = -2147483647                # điểm của hàng bị loại, như kernels.LOWEST


def compile_program(source, budget=1 << 24):
    return rust_core.compile_source(source, budget)


def _replace_skip(source, tree):
    """Đổi tên SKIP thành sqrt(-1.0) (NaN) tại đúng chỗ, giữ nguyên số dòng để báo lỗi khớp mã người dùng."""
    spots = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == SKIP:
            if not isinstance(node.ctx, ast.Load):
                raise BadRequest("SKIP là tên dành riêng, không gán được")
            spots.append((node.lineno, node.col_offset, node.end_col_offset))
    lines = [line.encode() for line in source.split("\n")]
    for line, start, end in sorted(spots, reverse=True):
        lines[line - 1] = lines[line - 1][:start] + b"sqrt(-1.0)" + lines[line - 1][end:]
    return b"\n".join(lines).decode()


def _annotation(arg):
    return arg.annotation.id if isinstance(arg.annotation, ast.Name) else None


class Program:
    """Một chương trình đã dịch cho một lược đồ cột."""

    def __init__(self, source, schema):
        if not isinstance(source, str) or not source.strip():
            raise BadRequest("mã chương trình phải là chuỗi không rỗng")
        if len(source) > MAX_SOURCE:
            raise BadRequest(f"mã chương trình dài quá {MAX_SOURCE} ký tự")
        source = textwrap.dedent(source.replace("\r\n", "\n"))
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError) as e:
            raise BadRequest(f"mã chương trình sai cú pháp: {e}") from None
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        extra = [n for n in tree.body if not isinstance(n, ast.FunctionDef) and not (
            isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))]
        if not functions or extra:
            raise BadRequest("mã chương trình chỉ gồm các hàm; hàm cuối là hàm chấm điểm")
        if any(f.name.startswith(RESERVED) for f in functions):
            raise BadRequest(f"tên hàm bắt đầu bằng {RESERVED} là tên dành riêng")
        entry = functions[-1]
        self.params = []                       # (tên, "sim" | "column" | "arg", kiểu, hàng cột vật lý)
        for arg in entry.args.args:
            name, type_ = arg.arg, _annotation(arg)
            column = schema.columns.get(name)
            if name == SIM:
                kind, want, row = "sim", ("f32",), None
            elif column is not None:
                if column.type == "tags":
                    raise BadRequest(f"cột tags {name} không đưa vào chương trình được; lọc bằng filter")
                kind, want, row = "column", ("i32",), column.row + 1
            else:
                kind, want, row = "arg", ("i32", "f32"), None
            if type_ not in want:
                raise BadRequest(f"tham số {name} phải được khai kiểu {' hoặc '.join(want)}")
            self.params.append((name, kind, type_, row))
        if entry.args.vararg or entry.args.kwarg or entry.args.kwonlyargs or entry.args.defaults \
                or entry.args.posonlyargs:
            raise BadRequest("hàm chấm điểm chỉ nhận tham số thường, không giá trị mặc định")
        self.args = {name: type_ for name, kind, type_, _ in self.params if kind == "arg"}
        if len(self.args) > MAX_ARGS:
            raise BadRequest(f"tối đa {MAX_ARGS} tham số do người hỏi truyền")
        self.source = source
        body = _replace_skip(source.replace("\r\n", "\n").replace("\r", "\n"), tree)
        try:
            self.over_scores = compile_program(body + self._kernel(entry.name, from_scores=True), BUDGET)
            self.over_sims = compile_program(body + self._kernel(entry.name, from_scores=False), BUDGET)
        except (ValueError, RecursionError) as e:
            raise BadRequest(f"không dịch được chương trình: {e}") from None
        self.loops = any(isinstance(n, (ast.While, ast.For)) for n in ast.walk(tree))
        self.key = hashlib.sha256(f"{source}\0{self.params}".encode()).hexdigest()

    def _kernel(self, entry, from_scores):
        """Nhân gọi hàm chấm điểm cho mỗi hàng. from_scores: sim ước lượng từ điểm 8 bit (vòng 1), hàng đã loại thì
        bỏ qua; không thì sim là mảng f32 của các ứng viên (vòng 2), cột là bảng gom riêng cho các ứng viên."""
        head = "sc: i32s, cols: i32s, offset: i32, pitch: i32, factor: f32" if from_scores \
            else "sims: f32s, cols: i32s, pitch: i32"
        head += "".join(f", p{i}: {t}" for i, t in enumerate(self.args.values()))
        lines = ["", f"def {RESERVED}row(t: index, {head}) -> f32:"]
        if from_scores:
            lines += ["    x = sc[offset + t]", f"    if x == {LOWEST}:", "        return 0.0"]
        values, arg = [], 0
        for i, (_, kind, _, row) in enumerate(self.params):
            if kind == "sim":
                values.append("f32(x) * factor" if from_scores else "sims[t]")
            elif kind == "column":
                lines.append(f"    c{i} = cols[{row} * pitch + t]")
                values.append(f"c{i}")
            else:
                values.append(f"p{arg}")
                arg += 1
        lines.append(f"    return {entry}({', '.join(values)})")
        return "\n".join(lines) + "\n"

    def describe(self):
        return dict(source=self.source, args=dict(self.args))

    def bind(self, args, label_id):
        """Kiểm tra tham số của một lần hỏi, trả danh sách giá trị theo thứ tự của nhân."""
        args = {} if args is None else args
        if not isinstance(args, dict) or set(args) != set(self.args):
            raise BadRequest(f"args phải gồm đúng các tham số: {sorted(self.args) or 'không có'}")
        out = []
        for name, type_ in self.args.items():
            v = args[name]
            number = isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
            if type_ == "i32" and isinstance(v, str):
                out.append(label_id(v))
            elif type_ == "i32" and number and isinstance(v, (int, np.integer)) and -2 ** 31 <= v < 2 ** 31:
                out.append(int(v))
            elif type_ == "f32" and number and abs(float(v)) <= float(np.finfo(np.float32).max):
                out.append(float(v))
            else:
                raise BadRequest(f"tham số {name} phải là " + ("số nguyên 32 bit hoặc chuỗi nhãn"
                                                                 if type_ == "i32" else "số hữu hạn"))
        return out


def keys(bits):
    """Số f32 (đọc dạng int32) -> int32 cùng thứ tự; NaN -> LOWEST. Khớp nhân KEYS trong kernels.py."""
    bits = bits.astype(np.int32)
    out = np.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    out[bits == np.int32(-2147483648)] = 0                      # -0.0 bằng +0.0
    out[(bits & 0x7FFFFFFF) > 0x7F800000] = LOWEST
    return out


def _run_cpu(program, n, scalars, arrays):
    try:
        return rust_core.run(program, n, scalars, arrays, backend="cpu")
    except rust_core.RustError as e:
        raise Fault(str(e)) from None


class Rank:
    """Một chương trình kèm tham số của một câu hỏi."""

    def __init__(self, program, args, scale):
        self.program, self.args = program, args
        self.factor = float(np.float32((scale / 127.0) ** 2))     # sim ước lượng = điểm 8 bit * factor

    def cpu_first_round(self, scores, cols, used):
        """Đổi tại chỗ điểm 8 bit của `used` hàng thành khoá thứ tự của chương trình. cols: [ncols+1, cap] int32."""
        if not used:
            return
        sc = np.ascontiguousarray(scores[:used])
        live = sc != LOWEST
        out = _run_cpu(self.program.over_scores, used, [0, cols.shape[1], self.factor, *self.args],
                       [sc.view(np.uint32).copy(), np.ascontiguousarray(cols).view(np.uint32).ravel()])
        scores[:used] = np.where(live, keys(out.view(np.int32)), LOWEST)

    def values(self, sims, cols):
        """Điểm chương trình (float32) của các ứng viên. sims: float64 chính xác; cols: [ncols+1, m] int32."""
        m = len(sims)
        out = _run_cpu(self.program.over_sims, m, [m, *self.args],
                       [np.ascontiguousarray(sims, np.float32).view(np.uint32).copy(),
                        np.ascontiguousarray(cols).view(np.uint32).ravel()])
        return out.view(np.float32).copy()
