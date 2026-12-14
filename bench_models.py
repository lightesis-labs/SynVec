"""Đo mô hình tạo vector và xếp hạng lại chạy trong SynVec (cần torch, transformers, card NVIDIA).

    python bench_models.py <thư mục chứa e5-base và bge-reranker-v2-m3> [--corpus THƯ_MỤC] [--out results_models.json]

Ngữ liệu: các đoạn văn trong tệp *.md của --corpus (mặc định thư mục của tệp này). Đo ba việc:
  1. chạy gộp lô có cho đúng từng bit như chạy từng câu không (float32 và float16);
  2. thời gian từng chặng của một câu hỏi: tách token (CPU), mô hình (card), chép kết quả về CPU, tìm vector;
  3. thông lượng khi nhiều agent hỏi cùng lúc, có và không gộp lô.
"""
import argparse
import gc
import json
import platform
import statistics
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch
import transformers

from synvec import models
from synvec.database import Database
from synvec.text import TextSearch

HERE = Path(__file__).resolve().parent


def specs(root, dtype, batch=1):
    common = dict(max_length=512, dtype=dtype, batch=batch)
    return dict(embed=dict(common, path=str(root / "e5-base"), pooling="mean", query_prefix="query: ",
                           passage_prefix="passage: "),
                rerank=dict(common, path=str(root / "bge-reranker-v2-m3")))


def paragraphs(folder):
    out = []
    for path in sorted(folder.glob("*.md")):
        for block in path.read_text(encoding="utf-8").split("\n\n"):
            text = " ".join(block.split())
            if 40 <= len(text) <= 1500 and not text.startswith(("|", "```")):
                out.append(text)
    return list(dict.fromkeys(out))


def set_batch(model, n):
    model.batch = model.combiner.limit = n


def release():
    """Trả bộ nhớ card của mô hình đã bỏ: mô hình và hàng đợi của nó trỏ vòng nhau nên phải thu gom trước."""
    gc.collect()
    torch.cuda.empty_cache()


def differ(a, b):
    a, b = np.asarray(a).reshape(len(a), -1), np.asarray(b).reshape(len(b), -1)
    return dict(items=len(a), items_not_bit_identical=int((a != b).any(axis=1).sum()),
                max_abs_diff=float(np.abs(a - b).max()))


def determinism(embedder, reranker, texts, queries):
    """So với chạy từng câu (lượt 1 văn bản, không đệm)."""
    pairs = ([queries[i % len(queries)] for i in range(len(texts))], texts)
    out = {}
    for name, model, run in (("embed", embedder, lambda: embedder.encode(texts, False)[0]),
                             ("rerank", reranker, lambda: reranker.encode(*pairs)[0])):
        set_batch(model, 1)
        alone = run()
        row = dict(alone_again=differ(alone, run()))
        for batch in (2, 8, 32):
            set_batch(model, batch)
            row[f"batch_{batch}"] = differ(alone, run())
        set_batch(model, 1)
        out[name] = row
    return out


def ms(samples):
    return dict(p50_ms=round(1000 * statistics.median(samples), 3),
                p95_ms=round(1000 * sorted(samples)[int(0.95 * (len(samples) - 1))], 3))


def stages(model, rows, times):
    """Một yêu cầu như models.Model.run (xếp theo độ dài, chia lượt `batch`), cộng giờ từng chặng qua các lượt."""
    t0 = time.perf_counter()
    encodings, _ = model.tokenize(*rows)
    order = sorted(range(len(encodings)), key=lambda i: len(encodings[i]["input_ids"]))
    took = dict(tokenize_cpu=time.perf_counter() - t0, model_gpu=0.0, copy_to_cpu=0.0)
    out = [None] * len(encodings)
    for lo in range(0, len(order), model.batch):
        chunk = order[lo:lo + model.batch]
        t0 = time.perf_counter()
        inputs = model.tokenizer.pad([encodings[i] for i in chunk], padding_side="right", return_tensors="pt",
                                     verbose=False)
        t1 = time.perf_counter()
        with torch.inference_mode():
            inputs = inputs.to(model.device)
            result = model.output(model.model(**inputs), inputs["attention_mask"])
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        for i, row in zip(chunk, result.float().cpu().numpy()):
            out[i] = row
        took["tokenize_cpu"] += t1 - t0
        took["model_gpu"] += t2 - t1
        took["copy_to_cpu"] += time.perf_counter() - t2
    for key, value in took.items():
        times.setdefault(key, []).append(value)
    return np.stack(out)


def latency(ts, col, queries, k, candidates):
    total = {}
    embed, rerank = {}, {}
    search, fetch, whole, whole_rerank = [], [], [], []
    for q in queries:
        vec = stages(ts.embedder, ([ts.embedder.query_prefix + q],), embed)
        t0 = time.perf_counter()
        hits = col.search_many(vec, candidates)[0]
        t1 = time.perf_counter()
        found = col.texts([h["id"] for h in hits])
        t2 = time.perf_counter()
        search.append(t1 - t0)
        fetch.append(t2 - t1)
        stages(ts.reranker, ([q] * len(found), list(found.values())), rerank)
        t0 = time.perf_counter()
        ts.search(col, [q], k=k)
        t1 = time.perf_counter()
        ts.search(col, [q], k=k, rerank=True, candidates=candidates)
        whole.append(time.perf_counter() - t1)
        total.setdefault("search_by_text", []).append(t1 - t0)
    return dict(embed_query={key: ms(v) for key, v in embed.items()}, vector_search=ms(search), read_texts=ms(fetch),
                rerank_candidates={key: ms(v) for key, v in rerank.items()},
                end_to_end=ms(total["search_by_text"]), end_to_end_with_rerank=ms(whole))


def agents(ts, col, queries, k, candidates, rerank, threads, per_thread):
    took, errors = [], []
    gate = threading.Barrier(threads + 1)

    def work(n):
        try:
            gate.wait()
            for i in range(per_thread):
                t0 = time.perf_counter()
                ts.search(col, [queries[(n * per_thread + i) % len(queries)]], k=k, rerank=rerank,
                          candidates=candidates)
                took.append(time.perf_counter() - t0)
        except BaseException as e:
            errors.append(e)

    workers = [threading.Thread(target=work, args=(n,)) for n in range(threads)]
    for w in workers:
        w.start()
    gate.wait()
    t0 = time.perf_counter()
    for w in workers:
        w.join()
    wall = time.perf_counter() - t0
    if errors:
        raise errors[0]
    return dict(queries_per_s=round(len(took) / wall, 1), **ms(took))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path)
    ap.add_argument("--corpus", type=Path, default=HERE)
    ap.add_argument("--out", type=Path, default=HERE / "results_models.json")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--candidates", type=int, default=50)
    ap.add_argument("--agents", type=int, default=16)
    a = ap.parse_args()
    texts = paragraphs(a.corpus)
    if len(texts) < a.candidates:
        raise SystemExit(f"ngữ liệu quá ít ({len(texts)} đoạn)")
    queries = [" ".join(t.split()[:8]) for t in texts[::max(1, len(texts) // 64)]]
    out = dict(env=dict(python=platform.python_version(), torch=torch.__version__,
                        transformers=transformers.__version__, numpy=np.__version__,
                        gpu=torch.cuda.get_device_name(0), os=platform.platform()),
               corpus=dict(paragraphs=len(texts), queries=len(queries), k=a.k, candidates=a.candidates))
    for dtype in ("float32", "float16"):
        t0 = time.perf_counter()
        embedder, reranker = models.load(specs(a.models, dtype), 0)
        row = out[dtype] = dict(load_s=round(time.perf_counter() - t0, 1))
        row["determinism"] = determinism(embedder, reranker, texts[:96], queries)
        ts = TextSearch(embedder, reranker)
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(tmp, gpu=0, snapshot_every_s=0)
            try:
                col = db.create("bench", "kb", embedder.dim)
                for batch in (1, 32):
                    set_batch(embedder, batch)
                    t0 = time.perf_counter()
                    ts.upsert(col, range(len(texts)), texts)
                    row[f"ingest_texts_per_s_batch_{batch}"] = round(len(texts) / (time.perf_counter() - t0), 1)
                set_batch(embedder, 1)
                row["latency"] = latency(ts, col, queries[:40], a.k, a.candidates)
                for rerank in (False, True):
                    for batch in (1, 8, 32):
                        set_batch(embedder, batch)
                        set_batch(reranker, batch)
                        key = f"agents_{a.agents}_{'rerank' if rerank else 'vector'}_batch_{batch}"
                        row[key] = agents(ts, col, queries, a.k, a.candidates, rerank, a.agents, 8 if rerank else 32)
                        print(dtype, key, row[key], flush=True)
            finally:
                db.close()
        row["gpu_peak_mb"] = torch.cuda.max_memory_allocated() >> 20
        del embedder, reranker, ts
        release()
        torch.cuda.reset_peak_memory_stats()     # sau khi bỏ mô hình cũ, kẻo đỉnh của lượt sau tính cả nó
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
