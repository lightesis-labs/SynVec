"""Gom cụm theo độ giống nhau (tuỳ chọn, cho tìm gần đúng): tâm cụm và gán hàng vào cụm.

Cụm chỉ quyết định hàng nằm ở đoạn nào. Tìm không kèm `probe` quét mọi đoạn nên kết quả không đổi; tìm có `probe`
chỉ quét các cụm có tâm gần câu hỏi nhất nên có thể sót hàng nằm ở cụm khác.
"""
import base64
import secrets

import numpy as np

MAX_CLUSTERS = 1024
SAMPLE_MIN, SAMPLE_PER_CLUSTER = 20_000, 64     # số hàng lấy mẫu để tìm tâm
ITERATIONS, SEED = 10, 0
TIE = 1e-5                                      # chênh dưới mức này (theo độ dài vector) coi là sát nút


def default_count(rows):
    return min(256, max(2, round(rows ** 0.5 / 4)))


def unit(x):
    x = np.asarray(x, np.float64)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.where(norm == 0, 1, norm)).astype(np.float32)


def similarity(v, centroids):
    """Tích vô hướng float64 của một vector với từng tâm; chỉ phụ thuộc vector và tâm."""
    return (centroids.astype(np.float64) * np.asarray(v, np.float64)).sum(axis=1)


def assign(vectors, centroids, chunk=4096):
    """Cụm của từng vector: tâm có tích vô hướng lớn nhất (hoà thì số nhỏ hơn).

    Phép nhân ma trận float32 làm tròn khác nhau tuỳ vị trí hàng trong lô, nên chỉ dùng để lọc: vector có từ hai tâm
    sát nút được tính lại bằng similarity(). Nhờ vậy xếp lại, ghi lại hay mở lại đều cho cùng một cụm."""
    out = np.empty(len(vectors), np.int64)
    for lo in range(0, len(vectors), chunk):
        block = np.asarray(vectors[lo:lo + chunk], np.float32)
        scores = block @ centroids.T
        best = scores.argmax(axis=1)
        slack = TIE * np.linalg.norm(block, axis=1)
        close = scores >= (scores[np.arange(len(block)), best] - slack)[:, None]
        for i in np.flatnonzero(close.sum(axis=1) > 1):
            near = np.flatnonzero(close[i])
            best[i] = near[np.argmax(similarity(block[i], centroids[near]))]
        out[lo:lo + chunk] = best
    return out


def kmeans(sample, n):
    """n tâm (độ dài 1) của mẫu, k-means theo góc. Hạt giống cố định; cụm rỗng giữ tâm cũ."""
    data = unit(sample)
    centroids = data[np.random.default_rng(SEED).choice(len(data), n, replace=False)].copy()
    for _ in range(ITERATIONS):
        labels = assign(data, centroids)
        order = np.argsort(labels, kind="stable")
        used, start = np.unique(labels[order], return_index=True)
        sums = np.add.reduceat(data[order].astype(np.float64), start, axis=0)
        moved = unit(sums)
        keep = np.abs(moved).sum(axis=1) > 0
        centroids[used[keep]] = moved[keep]
    return distinct(centroids)


def distinct(centroids):
    """Bỏ tâm gần như trùng tâm đứng trước (dữ liệu nhiều vector giống nhau): cụm trùng chỉ tốn lượt probe."""
    close = centroids @ centroids.T > 1 - TIE
    kept = []
    for i in range(len(centroids)):
        if not close[i, kept].any():
            kept.append(i)
    return centroids[kept]


def group_map(centroids, groups):
    """Số hiệu đoạn của từng cụm. groups None hoặc >= số cụm: mỗi cụm một đoạn. Ít hơn: các cụm gần nhau (k-means
    trên chính các tâm, hạt giống cố định) chung một đoạn; đoạn lớn thì card chỉ phải gọi vài lần nhưng probe quét
    cả đoạn nên quét nhiều hàng hơn P cụm (độ đúng không thấp hơn)."""
    n = len(centroids)
    if groups is None or groups >= n:
        return np.arange(n)
    return assign(centroids, kmeans(centroids, groups))


def encode(centroids, groups=None):
    """Bản ghi JSON để lưu cùng kho (đi theo khi sao lưu / khôi phục). groups: số đoạn (None: mỗi cụm một đoạn)."""
    data = base64.b64encode(np.ascontiguousarray(centroids, "<f4").tobytes()).decode("ascii")
    return dict(id=secrets.token_hex(8), n=len(centroids), data=data, groups=groups)


def decode(record, dim):
    """(mã, tâm [n, dim], đoạn của từng cụm [n]) từ bản ghi đã lưu; None nếu không gom cụm."""
    if not record:
        return None
    centroids = np.frombuffer(base64.b64decode(record["data"]), "<f4").reshape(int(record["n"]), dim)
    centroids = centroids.astype(np.float32)
    return record["id"], centroids, group_map(centroids, record.get("groups"))


def nearest(q, centroids, probe):
    """Số hiệu `probe` cụm có tâm gần câu hỏi nhất."""
    scores = similarity(np.asarray(q, np.float32), centroids)      # cùng cách tính với assign
    return frozenset(np.lexsort((np.arange(len(scores)), -scores))[:probe].tolist())
