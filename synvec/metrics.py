"""Số đo của máy chủ ở dạng văn bản Prometheus (GET /metrics).

Khoá của một dự án chỉ thấy yêu cầu và bộ sưu tập của dự án đó; khoá trong "metrics_keys" (người vận hành) thấy mọi
dự án. Số bộ nhớ card là số chung của cả máy (/v1/health cũng cho biết).
"""
import threading
from bisect import bisect_left

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
# (tên số đo, khoá trong Collection.info(), loại, mô tả)
COLLECTION_METRICS = (
    ("synvec_collection_rows", "rows", "gauge", "Rows that are not deleted"),
    ("synvec_collection_dead_rows", "dead", "gauge", "Deleted rows awaiting compaction"),
    ("synvec_collection_segments", "segments", "gauge", "Index segments"),
    ("synvec_collection_resident_segments", "resident_segments", "gauge", "Index segments held on the card"),
    ("synvec_collection_searches_total", "searches", "counter", "Vector queries since the server started"),
    ("synvec_collection_scans_total", "scans", "counter", "Scan passes (queries arriving together share one)"),
)


def labels(**values):
    def escape(v):
        return str(v).replace("\\", r"\\").replace('"', r'\"').replace("\n", r"\n")

    return "{" + ",".join(f'{k}="{escape(v)}"' for k, v in values.items()) + "}"


def family(out, name, kind, text, samples):
    """samples: [(đuôi tên, nhãn, giá trị)]."""
    out.append(f"# HELP {name} {text}\n# TYPE {name} {kind}\n")
    out.extend(f"{name}{suffix}{label} {value}\n" for suffix, label, value in samples)


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = {}                  # (dự án, thao tác, mã) -> [số lần theo từng ngưỡng..., tổng giây]

    def observe(self, tenant, action, status, seconds):
        key = (tenant, action, status)
        with self.lock:
            series = self.requests.get(key)
            if series is None:
                series = self.requests[key] = [0] * (len(BUCKETS) + 1) + [0.0]
            series[bisect_left(BUCKETS, seconds)] += 1
            series[-1] += seconds

    def _request_samples(self, tenant):
        with self.lock:
            series = sorted((k, list(v)) for k, v in self.requests.items() if tenant is None or k[0] == tenant)
        for (owner, action, status), values in series:
            base = dict(tenant=owner, action=action, status=status)
            total = 0
            for bound, count in zip((*BUCKETS, "+Inf"), values):
                total += count
                yield "_bucket", labels(**base, le=bound), total
            yield "_sum", labels(**base), round(values[-1], 6)
            yield "_count", labels(**base), total

    def render(self, db, tenant=None, server=None):
        """tenant None: người vận hành, thấy mọi dự án và số của cổng mạng (`server`)."""
        out = []
        family(out, "synvec_request_duration_seconds", "histogram",
               "Time from request head to reply, by action and status", self._request_samples(tenant))

        def visible(owner):
            return tenant is None or owner == tenant

        infos = [(labels(tenant=owner, collection=name), col.info())
                 for (owner, name), col in sorted(list(db.cols.items())) if visible(owner)]
        for metric, key, kind, text in COLLECTION_METRICS:
            family(out, metric, kind, text, [("", label, info[key]) for label, info in infos])
        family(out, "synvec_collection_broken", "gauge", "Collections that could not be opened",
               [("", labels(tenant=owner, collection=name), 1) for owner, name in sorted(list(db.broken))
                if visible(owner)])
        family(out, "synvec_gpu_used_bytes", "gauge", "Card memory used by the index", [("", "", db.gpu_used)])
        family(out, "synvec_gpu_budget_bytes", "gauge", "Card memory the index may use", [("", "", db.budget)])
        if tenant is None and server is not None:
            family(out, "synvec_connections_turned_away_total", "counter", "Connections over max_connections",
                   [("", "", server.turned_away)])
            family(out, "synvec_tls_handshake_failures_total", "counter", "Failed TLS handshakes",
                   [("", "", server.handshake_failures)])
        return "".join(out)
