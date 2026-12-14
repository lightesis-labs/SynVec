"""Đo độ đúng tìm kiếm tiếng Việt của SynVec trên hai bộ có sẵn đáp án (cần torch, transformers, pyarrow, card NVIDIA).

    python -I -X utf8 eval_vi.py <thư mục mô hình> <thư mục dữ liệu> [--out results_eval_vi.json] [--sets ...] [--queries N] [--speed]

<thư mục dữ liệu> chứa:
  zalo-legal/  corpus.jsonl, queries.jsonl, qrels/test.jsonl   (GreenNode/zalo-ai-legal-text-retrieval-vn)
  viquad/      data/*-00000-of-00001.parquet                   (taidng/UIT-ViQuAD2.0)
Dữ liệu tải từ ngoài nên chạy bằng -I. Ghi qua SynVec, hỏi qua TextSearch; so: chỉ tìm theo vector, và xếp hạng lại
10 / 20 / 50 / 100 đoạn đầu (float32 và float16). "viquad_mteb" dựng đúng như MTEB để đối chiếu với số công bố.
--speed: thay vì chấm độ đúng, đo thời gian chờ một câu hỏi theo từng cách chạy mô hình xếp hạng lại.
"""
import argparse
import json
import platform
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))      # với -I thư mục của tệp này không tự nằm trong đường dẫn

import numpy as np                                  # noqa: E402
import torch                                        # noqa: E402
import transformers                                 # noqa: E402

from bench_models import release, set_batch, specs  # noqa: E402
from synvec import models                           # noqa: E402
from synvec.database import Database                # noqa: E402
from synvec.text import TextSearch                  # noqa: E402

CANDIDATES = (10, 20, 50, 100)
BATCH = 8               # lô lớn hơn làm bộ nhớ tiến trình (tính cả phần giữ trên card) phình nhanh trên Windows
DEPTH = max(CANDIDATES)
SEED = 42


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def joined(title, text):
    return f"{title or ''} {text}".strip()


def zalo(root, limit):
    """(tài liệu, câu hỏi, tập tài liệu đúng của từng câu)."""
    corpus = jsonl(root / "zalo-legal" / "corpus.jsonl")
    pos = {r["_id"]: i for i, r in enumerate(corpus)}
    asked = {r["_id"]: r["text"] for r in jsonl(root / "zalo-legal" / "queries.jsonl")}
    relevant = {}
    for r in jsonl(root / "zalo-legal" / "qrels" / "test.jsonl"):
        if r["score"] > 0:
            relevant.setdefault(r["query-id"], set()).add(pos[r["corpus-id"]])
    picked = list(relevant)[:limit]
    return [joined(r.get("title"), r["text"]) for r in corpus], [asked[q] for q in picked], [relevant[q] for q in picked]


def viquad_rows(root, split):
    import pyarrow.parquet as pq
    return pq.read_table(root / "viquad" / "data" / f"{split}-00000-of-00001.parquet").to_pylist()


def answer(row):
    texts = (row["answers"] or {}).get("text")
    return texts[0] if texts is not None and len(texts) else None


def viquad(root, limit):
    """Kho là mọi đoạn văn khác nhau của cả ba phần; câu hỏi là câu có đáp án của phần validation."""
    docs = {}
    for split in ("train", "validation", "test"):
        for r in viquad_rows(root, split):
            docs.setdefault(joined(r["title"], r["context"]), len(docs))
    asked = [r for r in viquad_rows(root, "validation") if answer(r)]
    picked = [asked[i] for i in np.random.default_rng(SEED).permutation(len(asked))[:limit]]
    return (list(docs), [r["question"] for r in picked],
            [{docs[joined(r["title"], r["context"])]} for r in picked])


def viquad_mteb(root, limit):
    """Như VieQuADRetrieval của MTEB 1.38.41: đoạn văn VÀ câu trả lời đều là tài liệu, cả hai tính là đúng."""
    rows = viquad_rows(root, "validation")
    rows = [rows[i] for i in np.random.default_rng(SEED).permutation(len(rows))]        # datasets.shuffle(seed=42)
    rows = [r for r in rows if answer(r)]
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    docs, seen, queries, relevant = [], {}, [], []
    for r in (rows[i] for i in order[:2048]):
        for text in (r["context"], answer(r)):
            if text not in seen:
                seen[text] = len(docs)
                docs.append(joined(r["title"], text))
        queries.append(r["question"])
        relevant.append({seen[r["context"]], seen[answer(r)]})
    return docs, queries[:limit], relevant[:limit]


def per_query(ranked, relevant):
    """{thước đo: giá trị của từng câu}; ranked: id theo thứ hạng của từng câu."""
    out = {name: [] for name in ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10")}
    for ids, rel in zip(ranked, relevant):
        top = [i in rel for i in ids[:10]]
        for k in (1, 5, 10):
            out[f"recall@{k}"].append(sum(top[:k]) / len(rel))
        out["mrr@10"].append(next((1 / (n + 1) for n, ok in enumerate(top) if ok), 0.0))
        ideal = sum(1 / np.log2(n + 2) for n in range(min(len(rel), 10)))
        out["ndcg@10"].append(sum(1 / np.log2(n + 2) for n, ok in enumerate(top) if ok) / ideal)
    return {name: np.array(values) for name, values in out.items()}


def mean(values):
    return {name: round(float(v.mean()), 4) for name, v in values.items()}


def reorder(ids, scores, n):
    """Thứ tự TextSearch trả về khi candidates = n: (điểm giảm, id tăng) trong n đoạn đầu."""
    head = sorted(range(min(n, len(ids))), key=lambda i: (-scores[i], ids[i]))
    return [ids[i] for i in head] + ids[n:]


def rerank(reranker, docs, queries, ranked):
    scores, t0 = [], time.perf_counter()
    for i, (q, ids) in enumerate(zip(queries, ranked), 1):
        scores.append(reranker.encode([q] * len(ids), [docs[d] for d in ids])[0])
        if i % 100 == 0:
            release()
            print(f"  xếp hạng lại {i}/{len(queries)} câu, {time.perf_counter() - t0:.0f} s", flush=True)
    return scores


def reranked(docs_ranked, scores, relevant, base):
    """Thước đo theo từng số ứng viên, kèm mức tăng recall@1 so với chỉ tìm vector (nửa khoảng tin cậy 95%)."""
    out = {}
    for n in CANDIDATES:
        values = per_query([reorder(ids, s, n) for ids, s in zip(docs_ranked, scores)], relevant)
        gain = values["recall@1"] - base["recall@1"]
        out[str(n)] = dict(mean(values), recall1_gain=round(float(gain.mean()), 4),
                           recall1_gain_ci95=round(float(1.96 * gain.std(ddof=1) / np.sqrt(len(gain))), 4))
    return out


def exact_top(vectors, queries, depth):
    out = []
    for q in queries:
        s = vectors @ q
        top = np.argpartition(-s, depth - 1)[:depth]
        out.append([int(i) for i in top[np.lexsort((top, -s[top]))]])
    return out


def index(col, embedder, docs):
    """Ghi cả kho (lô BATCH cho nhanh: vector lệch tối đa vài 1e-7 so với lô 1). Trả (vector, số đoạn bị cắt)."""
    set_batch(embedder, BATCH)
    vectors, truncated = [], 0
    col.claim_embedder(embedder.fingerprint, write=True)
    for lo in range(0, len(docs), 1000):
        chunk = docs[lo:lo + 1000]
        v, cut = embedder.encode(chunk, False)
        col.upsert(range(lo, lo + len(chunk)), v, texts=chunk)
        vectors.append(v)
        truncated += cut
        release()
        print(f"  đã ghi {lo + len(chunk)}/{len(docs)}", flush=True)
    set_batch(embedder, 1)
    return np.concatenate(vectors), truncated


def speed(col, ts, a, queries):
    """Thời gian chờ giữa (ms) của một câu hỏi có xếp hạng lại, k = 10, cho từng kiểu số và cỡ lô; mỗi ô đo hai lượt."""
    out = {}
    for dtype in ("float32", "float16"):
        ts.reranker = None                  # bỏ mô hình cũ trước khi nạp mô hình mới
        release()
        ts.reranker = models.Reranker(specs(a.models, dtype)["rerank"], "cuda:0")
        for batch in (1, BATCH):
            set_batch(ts.reranker, batch)
            for q in queries:               # chạy nóng: lượt đầu còn lẫn việc cấp phát bộ nhớ card
                ts.search(col, [q], k=10, rerank=True, candidates=DEPTH)
            row = out[f"{dtype}_batch{batch}"] = {str(n): [] for n in CANDIDATES}
            for _ in range(2):
                for n in CANDIDATES:
                    took = []
                    for q in queries:
                        t0 = time.perf_counter()
                        ts.search(col, [q], k=10, rerank=True, candidates=n)
                        took.append(time.perf_counter() - t0)
                    row[str(n)].append(round(1000 * statistics.median(took), 1))
            print(dtype, batch, row, flush=True)
    ts.reranker = None
    release()
    return out


def evaluate(name, data, a, ts, with_rerank):
    docs, queries, relevant = data
    print(name, f"{len(docs)} tài liệu, {len(queries)} câu", flush=True)
    out = dict(docs=len(docs), queries=len(queries))
    with tempfile.TemporaryDirectory() as tmp:
        db = Database(tmp, gpu=0, snapshot_every_s=0)
        try:
            col = db.create("eval", name.replace("_", "-"), ts.embedder.dim)
            vectors, out["truncated_docs"] = index(col, ts.embedder, docs)
            if a.speed:
                out["speed_p50_ms"] = speed(col, ts, a, queries[:30])
                return out
            depth = min(DEPTH, len(docs))
            ranked = [[h["id"] for h in hits] for lo in range(0, len(queries), 8)
                      for hits in ts.search(col, queries[lo:lo + 8], k=depth)]
            exact = exact_top(vectors, ts.embedder.encode(queries, True)[0], depth)
            out["index_overlap_with_exact"] = round(float(np.mean(
                [len(set(x) & set(y)) / depth for x, y in zip(ranked, exact)])), 5)
            base = per_query(ranked, relevant)
            out["vector"], out["vector_exact"] = mean(base), mean(per_query(exact, relevant))
            if with_rerank:             # mỗi lúc chỉ giữ một mô hình xếp hạng lại trên card
                ts.reranker = models.Reranker(specs(a.models, "float32")["rerank"], "cuda:0")
                set_batch(ts.reranker, BATCH)   # lệch tối đa vài 1e-5 so với lô 1; đường lô 1 được so lại bên dưới
                scores = rerank(ts.reranker, docs, queries, ranked)
                out["rerank_float32"] = reranked(ranked, scores, relevant, base)
                set_batch(ts.reranker, 1)
                timed = queries[:30]
                out["p50_ms"], out["product_path_top10_differs"] = {}, {}
                for n in CANDIDATES:
                    took, differs = [], 0
                    for q, ids, s in zip(timed, ranked, scores):
                        t0 = time.perf_counter()
                        hits = ts.search(col, [q], k=10, rerank=True, candidates=n)[0]
                        took.append(time.perf_counter() - t0)
                        differs += [h["id"] for h in hits] != reorder(ids, s, n)[:min(10, len(ids))]
                    out["p50_ms"][str(n)] = round(1000 * statistics.median(took), 1)
                    out["product_path_top10_differs"][str(n)] = f"{differs}/{len(timed)}"
                ts.reranker = None              # bỏ bản float32 trước khi nạp float16
                release()
                fast = models.Reranker(specs(a.models, "float16", BATCH)["rerank"], "cuda:0")
                out["rerank_float16"] = reranked(ranked, rerank(fast, docs, queries, ranked), relevant, base)
                del fast
                release()
        finally:
            db.close()
    return out


def main():
    loaders = dict(viquad_mteb=(viquad_mteb, False), viquad=(viquad, True), zalo=(zalo, True))
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, help="mặc định results_eval_vi.json (--speed: results_eval_vi_speed.json)")
    ap.add_argument("--speed", action="store_true", help="đo thời gian chờ thay cho độ đúng")
    ap.add_argument("--sets", nargs="+", choices=list(loaders), default=list(loaders))
    ap.add_argument("--queries", type=int, default=1000, help="số câu hỏi tối đa mỗi bộ (viquad_mteb: 2048)")
    a = ap.parse_args()
    out_path = a.out or HERE / ("results_eval_vi_speed.json" if a.speed else "results_eval_vi.json")
    ts = TextSearch(models.Embedder(specs(a.models, "float32")["embed"], "cuda:0"))
    out = dict(env=dict(python=platform.python_version(), torch=torch.__version__,
                        transformers=transformers.__version__, numpy=np.__version__,
                        gpu=torch.cuda.get_device_name(0), os=platform.platform()),
               settings=dict(max_length=512, seed=SEED, candidates=CANDIDATES, queries_limit=a.queries), sets={})
    for name in a.sets:
        load, with_rerank = loaders[name]
        if a.speed and not with_rerank:
            continue
        limit = 2048 if name == "viquad_mteb" else a.queries
        out["sets"][name] = evaluate(name, load(a.data, limit), a, ts, with_rerank)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(out["sets"][name], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
