"""Bản tham chiếu độc lập cho lọc theo nhãn, thời hạn, chương trình điểm, gộp nhóm, đa dạng hoá và ghi có điều kiện.

Như reference.py: không dùng gì của gói synvec (và cả SynBit). Bộ lọc tính bằng Python thuần trên từng hàng;
chương trình điểm là hàm Python làm việc với số NumPy float32.
"""
import numpy as np

from reference import C_MAX, EDGE, TARGET, exact_scores, quantize

GROUP_C_MAX = 1024


def matches(row, flt, types):
    """row: {cột: giá trị}; chữ là chuỗi hoặc None, tags là danh sách."""
    if flt is None:
        return True
    for name, cond in flt.items():
        if name == "$and":
            ok = all(matches(row, f, types) for f in cond)
        elif name == "$or":
            ok = any(matches(row, f, types) for f in cond)
        elif name == "$not":
            ok = not matches(row, cond, types)
        else:
            ok = holds(row[name], cond, types[name])
        if not ok:
            return False
    return True


def holds(value, cond, type_):
    if isinstance(cond, dict):
        (op, arg), = cond.items()
        if op == "not":
            return not holds(value, arg, type_)
        if type_ == "tags":
            return (all if op == "all" else any)(a in value for a in arg)
        return value in list(arg)
    if type_ == "int":
        lo, hi = cond if isinstance(cond, (list, tuple)) else (cond, cond)
        return lo <= value <= hi
    return cond in value if type_ == "tags" else value == cond


def mmr(vec, value, k, weight):
    chosen = [0]
    closest = exact_scores(vec, vec[0])
    while len(chosen) < min(k, len(value)):
        best, where = None, None
        for i in range(len(value)):
            if i in chosen:
                continue
            near = float(closest[i])
            gain = (1.0 - weight) * float(value[i]) - weight * near
            if best is None or gain > best:
                best, where = gain, i
        chosen.append(where)
        closest = np.maximum(closest, exact_scores(vec, vec[where]))
    return chosen


class Oracle:
    def __init__(self, columns, scale):
        """columns: như lúc tạo bộ sưu tập (tên, hoặc {"name", "type"})."""
        self.types = {c if isinstance(c, str) else c["name"]: "int" if isinstance(c, str) else c["type"]
                      for c in columns}
        self.scale = scale
        self.rows = {}                      # id -> (vec float32, cột, giờ hết hạn | None)

    def upsert(self, ids, vecs, cols=None, expires=None):
        empty = {"int": 0, "text": None, "tags": []}
        for i, rid in enumerate(ids):
            c = (cols[i] if cols else None) or {}
            row = {n: c.get(n, empty[t]) for n, t in self.types.items()}
            row = {n: list(dict.fromkeys(v)) if self.types[n] == "tags" else v for n, v in row.items()}
            when = expires[i] if isinstance(expires, list) else expires
            self.rows[int(rid)] = (np.asarray(vecs[i], np.float32).copy(), row, when)

    def delete(self, ids):
        for rid in ids:
            self.rows.pop(int(rid), None)

    def search(self, q, k=10, flt=None, refine=True, exclude_ids=(), program=None, min_score=None, group_by=None,
               diversity=None, now=None):
        """program: hàm f(sim float32, hàng) -> float32 (NaN: loại). Trả [(id, score, similarity)]."""
        q = np.asarray(q, np.float32)
        skip = set(exclude_ids or ())
        ids = [rid for rid, (_, row, when) in self.rows.items()
               if rid not in skip and (when is None or now is None or when > now) and matches(row, flt, self.types)]
        if not ids or k <= 0:
            return []
        ids = np.array(ids, np.int64)
        vec = np.stack([self.rows[i][0] for i in ids])
        s8 = quantize(vec, self.scale) @ quantize(q, self.scale)
        if program is None:
            first = s8.astype(np.float64)
        else:
            factor = np.float32((self.scale / 127.0) ** 2)
            first = np.array([program(np.float32(int(s)) * factor, self.rows[i][1])
                              for s, i in zip(s8, ids.tolist())], np.float64)
            keep = ~np.isnan(first)
            ids, vec, first = ids[keep], vec[keep], first[keep]
            if not len(ids):
                return []
        order = np.lexsort((ids, -(first + 0.0)))
        ids, vec = ids[order], vec[order]

        if group_by is not None or diversity:
            want, limit = max(TARGET, 4 * k), max(GROUP_C_MAX, k)
            c_max = limit if refine else min(want, limit)
            c = min(want, c_max)
        else:
            c_max, c = max(C_MAX if refine else TARGET, k), max(TARGET, k)
        while True:
            m = min(c, len(ids))
            sim = exact_scores(vec[:m], q)
            value = sim if program is None else np.array(
                [program(np.float32(s), self.rows[i][1]) for s, i in zip(sim, ids[:m].tolist())], np.float64)
            order = [int(i) for i in np.lexsort((ids[:m], -value)) if np.isfinite(value[i])]   # vô cực bị loại ở vòng chính xác
            if group_by is not None:
                seen, kept = set(), []
                for i in order:
                    key = self.rows[int(ids[i])][1][group_by]
                    if key is None:
                        kept.append(i)
                    elif key not in seen:
                        seen.add(key)
                        kept.append(i)
                order = kept
            top = order[:k]
            short = len(top) < k and (group_by is not None or program is not None)
            if not (refine and m >= c and c < c_max and (short or (top and max(top) >= EDGE * m))):
                break
            c = min(2 * c, c_max)
        if min_score is not None:
            order = [i for i in order if value[i] >= min_score]
            top = order[:k]
        if diversity and len(order) > 1:
            pool = order[:max(TARGET, 4 * k)]
            top = [pool[j] for j in mmr(vec[pool], value[pool], k, diversity)]
        return [(int(ids[i]), float(value[i]), float(sim[i])) for i in top]
