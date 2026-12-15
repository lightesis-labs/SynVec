"""Cột của bộ sưu tập và bộ lọc.

Cột khai báo lúc tạo: tên (cột số nguyên 32 bit), {"name": ..., "type": "text"} (một nhãn chữ), hoặc
{"name": ..., "type": "tags", "max": M} (tối đa M nhãn chữ). Dưới máy mọi cột đều là int32: nhãn chữ là số thứ tự
trong bảng `labels` của kho (1, 2, ...; 0 = không có), cột tags chiếm M cột liền nhau. Không băm nên không đụng độ.

Bộ sưu tập có ttl thêm một cột ẩn "_expires" (giây kể từ TTL_EPOCH; lớn nhất = không hết hạn); hàng quá hạn bị loại
khỏi mọi lần tìm như một điều kiện lọc và được dọn sau.

Bộ lọc: {cột: điều kiện, ...} (mọi điều kiện cùng đúng), thêm "$or": [bộ lọc...], "$and": [...], "$not": bộ lọc.
  cột số:   5 | [thấp, cao] | {"in": [..]} | {"not": điều kiện}
  cột chữ:  "a" | {"in": [..]} | {"not": điều kiện}
  cột tags: "a" | {"any": [..]} (hoặc "in") | {"all": [..]} | {"not": điều kiện}
Phần "mọi điều kiện cùng đúng" gồm khoảng số / bằng một nhãn đi đường nhanh (biên min-max, như trước); phần còn lại
thành mã hậu tố cho nhân lọc trên card (FILTER trong kernels.py) hoặc mặt nạ NumPy trên CPU: kết quả như nhau.
"""
import numpy as np

from .errors import BadRequest

I32_MIN, I32_MAX = -2147483648, 2147483647
EXPIRES = "_expires"
TTL_EPOCH = 1_735_689_600                    # 2025-01-01 UTC: int32 giây đủ dùng tới khoảng năm 2093
NEVER = I32_MAX
MAX_PHYSICAL = 60
MAX_TAGS = 32
MAX_LABEL = 256                              # ký tự
MAX_DEPTH, MAX_NODES, MAX_VALUES = 12, 200, 10_000      # độ sâu giữ chồng của nhân lọc dưới 32 bit
UNKNOWN = -1                                 # nhãn chưa từng ghi: không hàng nào mang

# mã lệnh của chương trình lọc hậu tố (khớp nhân FILTER)
OP_RANGE, OP_IN, OP_AND, OP_OR, OP_NOT, OP_TRUE, OP_FALSE = 1, 2, 3, 4, 5, 6, 7


def is_int(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def check_label(value, what):
    if not isinstance(value, str) or not value or len(value) > MAX_LABEL:
        raise BadRequest(f"{what} phải là chuỗi từ 1 đến {MAX_LABEL} ký tự")
    try:
        value.encode()
    except UnicodeEncodeError:
        raise BadRequest(f"{what} có ký tự không ghi được (nửa cặp UTF-16)") from None
    return value


class Column:
    __slots__ = ("name", "type", "row", "width")

    def __init__(self, name, type_, row, width):
        self.name, self.type, self.row, self.width = name, type_, row, width


class Schema:
    def __init__(self, spec, ttl):
        """spec: danh sách đã kiểm tra gồm chuỗi (cột số) hoặc {"name", "type"[, "max"]}."""
        self.spec, self.ttl = list(spec), bool(ttl)
        self.columns, self.physical = {}, []
        for c in self.spec:
            name, type_, width = (c, "int", 1) if isinstance(c, str) else (c["name"], c["type"], c.get("max", 1))
            self.columns[name] = Column(name, type_, len(self.physical), width)
            self.physical += [name] if type_ != "tags" else [f"{name}#{i}" for i in range(width)]
        if self.ttl:
            self.physical.append(EXPIRES)
        self.plain = not self.ttl and all(c.type == "int" for c in self.columns.values())

    @classmethod
    def create(cls, columns, ttl, check_name):
        """Kiểm tra yêu cầu tạo bộ sưu tập."""
        if not isinstance(columns, (list, tuple)):
            raise BadRequest("columns phải là danh sách cột")
        if not isinstance(ttl, (bool, np.bool_)):
            raise BadRequest("ttl phải là true hoặc false")
        spec, names = [], set()
        for c in columns:
            if isinstance(c, str):
                entry, name = c, c
            elif isinstance(c, dict) and set(c) <= {"name", "type", "max"} and "name" in c:
                name, type_ = c["name"], c.get("type", "int")
                if type_ not in ("int", "text", "tags"):
                    raise BadRequest("type của cột phải là int, text hoặc tags")
                if "max" in c and type_ != "tags":
                    raise BadRequest("max chỉ dùng cho cột tags")
                if type_ == "tags":
                    width = c.get("max", 4)
                    if not is_int(width) or not 1 <= width <= MAX_TAGS:
                        raise BadRequest(f"max của cột tags phải là số nguyên từ 1 đến {MAX_TAGS}")
                    entry = dict(name=name, type=type_, max=int(width))
                else:
                    entry = name if type_ == "int" else dict(name=name, type=type_)
            else:
                raise BadRequest('mỗi cột là tên, hoặc {"name": ..., "type": "int" | "text" | "tags"}')
            check_name("cột", name, path=False)
            if name == EXPIRES:
                raise BadRequest(f"{EXPIRES} là tên dành riêng")
            if name in names:
                raise BadRequest("tên cột trùng")
            names.add(name)
            spec.append(entry)
        out = cls(spec, ttl)
        if len(out.physical) > MAX_PHYSICAL:
            raise BadRequest(f"quá {MAX_PHYSICAL} cột (cột tags tính bằng số nhãn tối đa, ttl tính thêm 1)")
        return out

    @classmethod
    def from_meta(cls, meta):
        if "schema" in meta:
            return cls(meta["schema"], meta.get("ttl", False))
        return cls(meta["columns"], False)

    def meta(self):
        """Phần cấu hình ghi vào kho. Bộ chỉ có cột số ghi y như bản cũ."""
        if self.plain:
            return dict(columns=self.physical)
        return dict(columns=self.physical, schema=self.spec, ttl=self.ttl)

    def names(self):
        return list(self.columns)

    def column(self, name):
        col = self.columns.get(name)
        if col is None:
            raise BadRequest(f"không có cột {name}")
        return col

    # ---------- hàng ----------
    def encode(self, rows_cols, m, label_of, ttl_s, now):
        """rows_cols: None hoặc m đối tượng {cột: giá trị}. ttl_s: None, một số giây cho cả lô, hoặc m giá trị (None:
        không hết hạn). label_of(chuỗi) -> số thứ tự của nhãn (cấp mới nếu chưa có). Trả int32[m, số cột vật lý]."""
        out = np.zeros((m, len(self.physical)), np.int32)
        if rows_cols is not None and len(rows_cols) != m:
            raise BadRequest("số bộ cột khác số vector")
        for i, cols in enumerate(rows_cols if rows_cols is not None else ()):
            cols = {} if cols is None else cols
            if not isinstance(cols, dict):
                raise BadRequest("cột của mỗi hàng phải là đối tượng {tên cột: giá trị}")
            unknown = set(cols) - set(self.columns)
            if unknown:
                raise BadRequest(f"cột không có trong lược đồ: {sorted(map(str, unknown))}")
            for name, v in cols.items():
                col = self.columns[name]
                if col.type == "int":
                    if not is_int(v) or not I32_MIN < v <= I32_MAX:
                        raise BadRequest(f"cột {name} phải là số nguyên 32 bit (khác {I32_MIN})")
                    out[i, col.row] = v
                elif v is None:
                    continue
                elif col.type == "text":
                    out[i, col.row] = label_of(check_label(v, f"cột {name}"))
                else:
                    if not isinstance(v, (list, tuple)):
                        raise BadRequest(f"cột {name} phải là danh sách nhãn")
                    tags = list(dict.fromkeys(check_label(t, f"nhãn của cột {name}") for t in v))
                    if len(tags) > col.width:
                        raise BadRequest(f"cột {name} nhận tối đa {col.width} nhãn mỗi hàng")
                    out[i, col.row:col.row + len(tags)] = [label_of(t) for t in tags]
        if ttl_s is not None and not self.ttl:
            raise BadRequest("bộ sưu tập này tạo không có ttl")
        if self.ttl:
            out[:, -1] = self._expires(ttl_s, m, now)
        return out

    def _expires(self, ttl_s, m, now):
        values = list(ttl_s) if isinstance(ttl_s, (list, tuple)) else [ttl_s] * m
        if len(values) != m:
            raise BadRequest("ttl_s phải là một số hoặc danh sách dài bằng ids")
        out = np.full(m, NEVER, np.int32)
        for i, t in enumerate(values):
            if t is None:
                continue
            if isinstance(t, bool) or not isinstance(t, (int, float, np.integer, np.floating)) or not 0 < t < 2 ** 31:
                raise BadRequest("ttl_s phải là số giây dương")
            out[i] = min(NEVER - 1, int(np.ceil(now - TTL_EPOCH + t)))      # sống ít nhất t giây, chưa tới t + 1
        return out

    def decode(self, values, label):
        """values: int32 các cột vật lý của một hàng. label(số) -> chuỗi. Trả {cột: giá trị}."""
        if self.plain:
            return {n: int(x) for n, x in zip(self.physical, values)}
        out = {}
        for col in self.columns.values():
            if col.type == "int":
                out[col.name] = int(values[col.row])
            elif col.type == "text":
                out[col.name] = label(int(values[col.row]))
            else:
                out[col.name] = [label(int(x)) for x in values[col.row:col.row + col.width] if x]
        return out

    def expires_at(self, values):
        """Giờ hết hạn (giây Unix) hoặc None."""
        if not self.ttl or values[len(self.physical) - 1] == NEVER:
            return None
        return int(values[len(self.physical) - 1]) + TTL_EPOCH

    # ---------- bộ lọc ----------
    def parse(self, flt):
        """Kiểm tra bộ lọc, trả cây điều kiện (nhãn còn là chuỗi). None: không lọc."""
        if flt is None:
            return None
        if not isinstance(flt, dict):
            raise BadRequest("filter phải là đối tượng {tên cột: điều kiện}")
        budget = [MAX_NODES, MAX_VALUES]
        return self._filter(flt, 1, budget)

    def _spend(self, budget, depth, values=0):
        budget[0] -= 1
        budget[1] -= values
        if depth > MAX_DEPTH or budget[0] < 0 or budget[1] < 0:
            raise BadRequest("filter quá lớn (lồng quá sâu, quá nhiều điều kiện hoặc quá nhiều giá trị)")

    def _filter(self, flt, depth, budget):
        if not isinstance(flt, dict):
            raise BadRequest("mỗi bộ lọc con phải là đối tượng")
        self._spend(budget, depth)
        parts = []
        for name, cond in flt.items():
            if name in ("$or", "$and"):
                if not isinstance(cond, (list, tuple)):
                    raise BadRequest(f"{name} cần danh sách bộ lọc")
                parts.append((name[1:], [self._filter(f, depth + 1, budget) for f in cond]))
            elif name == "$not":
                parts.append(("not", self._filter(cond, depth + 1, budget)))
            else:
                parts.append(self._condition(self.column(name), cond, depth + 1, budget))
        return ("and", parts)

    def _condition(self, col, cond, depth, budget):
        self._spend(budget, depth)
        name = col.name
        if isinstance(cond, dict):
            if len(cond) != 1:
                raise BadRequest(f'điều kiện của cột {name} phải có đúng một khoá ("in", "not", ...)')
            (op, arg), = cond.items()
            if op == "not":
                return ("not", self._condition(col, arg, depth + 1, budget))
            allowed = ("in", "any", "all") if col.type == "tags" else ("in",)
            if op not in allowed:
                raise BadRequest(f"cột {name} không dùng được điều kiện {op!r}")
            if not isinstance(arg, (list, tuple)):
                raise BadRequest(f'"{op}" của cột {name} cần một danh sách')
            self._spend(budget, depth, len(arg))
            if col.type == "int":
                if not all(is_int(x) for x in arg):
                    raise BadRequest(f"giá trị lọc của cột {name} phải là số nguyên")
                values = [int(x) for x in arg if I32_MIN < x <= I32_MAX]
            else:
                values = [check_label(x, f"giá trị lọc của cột {name}") for x in arg]
            if op == "all":
                return ("and", [("in", col.row, col.width, [v]) for v in values])
            return ("in", col.row, col.width, values)
        if col.type == "int":
            pair = cond if isinstance(cond, (list, tuple)) else (cond, cond)
            if len(pair) != 2 or not all(is_int(x) for x in pair):
                raise BadRequest(f"bộ lọc {name} phải là số nguyên hoặc [thấp, cao]")
            lo, hi = max(int(pair[0]), I32_MIN), min(int(pair[1]), I32_MAX)
            return ("range", col.row, lo, hi) if lo <= hi else ("false",)
        if not isinstance(cond, str):
            raise BadRequest(f'bộ lọc {name} phải là chuỗi, {{"in": [...]}} hoặc {{"not": ...}}')
        return ("in", col.row, col.width, [check_label(cond, f"giá trị lọc của cột {name}")])


def bind(node, label_id):
    """Đổi nhãn chuỗi trong cây thành số (label_id(chuỗi) trả UNKNOWN nếu chưa từng ghi)."""
    kind = node[0]
    if kind in ("and", "or"):
        return (kind, [bind(n, label_id) for n in node[1]])
    if kind == "not":
        return (kind, bind(node[1], label_id))
    if kind == "in":
        return (kind, node[1], node[2], sorted({label_id(v) if isinstance(v, str) else v for v in node[3]}))
    return node


def split(node, ncols, extra=()):
    """Tách cây đã bind thành (bounds [ncols+1, 2] hoặc None nếu chắc chắn không hàng nào thoả, phần còn lại hoặc
    None). extra: thêm các (cột, thấp, cao) phải thoả (hết hạn)."""
    bounds = np.tile(np.array([I32_MIN, I32_MAX], np.int64), (ncols + 1, 1))
    bounds[0] = (1, 1)
    rest = []
    todo = [("range", *e) for e in extra] + ([] if node is None else [node])
    empty = False
    while todo:
        n = todo.pop()
        kind = n[0]
        if kind == "and":
            todo += reversed(n[1])
        elif kind == "range" or (kind == "in" and n[2] == 1 and len(n[3]) == 1):
            row, lo, hi = (n[1], n[2], n[3]) if kind == "range" else (n[1], n[3][0], n[3][0])
            bounds[row + 1] = (max(lo, bounds[row + 1, 0]), min(hi, bounds[row + 1, 1]))
            empty = empty or bounds[row + 1, 0] > bounds[row + 1, 1]
        elif kind == "false" or (kind == "in" and not n[3]):
            empty = True
        elif kind != "true":
            rest.append(n)
    if empty:
        return None, None
    residual = None if not rest else rest[0] if len(rest) == 1 else ("and", rest)
    return bounds.astype(np.int32), residual


def compile_filter(node):
    """Cây -> mã hậu tố int32 cho nhân FILTER."""
    code = []

    def walk(n):
        kind = n[0]
        if kind in ("and", "or"):
            if not n[1]:
                code.append(OP_TRUE if kind == "and" else OP_FALSE)
                return
            walk(n[1][0])
            for child in n[1][1:]:              # gộp từng đôi: chồng chỉ sâu bằng độ lồng của cây
                walk(child)
                code.append(OP_AND if kind == "and" else OP_OR)
        elif kind == "not":
            walk(n[1])
            code.append(OP_NOT)
        elif kind == "range":
            code.extend((OP_RANGE, n[1] + 1, n[2], n[3]))
        elif kind == "in":
            code.extend((OP_IN, n[1] + 1, n[2], len(n[3]), *n[3]))
        else:
            code.append(OP_TRUE if kind == "true" else OP_FALSE)

    walk(node)
    return np.array(code, np.int32)


def mask(node, cols):
    """Đường CPU của nhân FILTER. cols: [ncols+1, n] (hàng 0 = còn sống). Trả mảng bool n phần tử."""
    n = cols.shape[1]
    kind = node[0]
    if kind in ("and", "or"):
        out = np.full(n, kind == "and")
        for child in node[1]:
            if kind == "and":
                out &= mask(child, cols)
            else:
                out |= mask(child, cols)
        return out
    if kind == "not":
        return ~mask(node[1], cols)
    if kind == "range":
        x = cols[node[1] + 1]
        return (x >= node[2]) & (x <= node[3])
    if kind == "in":
        values = np.array(node[3], np.int32)
        out = np.zeros(n, bool)
        for row in range(node[1] + 1, node[1] + 1 + node[2]):
            out |= np.isin(cols[row], values)
        return out
    return np.full(n, kind == "true")
