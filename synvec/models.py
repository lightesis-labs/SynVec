"""Mô hình tạo vector và xếp hạng lại, chạy bằng PyTorch trên cùng card với chỉ mục.

Chỉ cần khi cấu hình có mục "models" (phần còn lại của SynVec không cần torch). Mô hình đọc từ thư mục trên máy:
không tải qua mạng, chỉ nhận safetensors, không chạy mã đi kèm mô hình.

    "models": {
      "embed":  {"path": "...", "max_length": 512, "pooling": "mean",
                 "query_prefix": "query: ", "passage_prefix": "passage: "},
      "rerank": {"path": "...", "max_length": 512}}

max_length: số token tối đa (phần thừa bị cắt). pooling ("mean" hoặc "cls") và các tiền tố lấy theo tài liệu của mô
hình. batch: số văn bản tối đa mỗi lượt chạy mô hình (mặc định 1). dtype: "float32" (mặc định) hoặc "float16".
"""
import hashlib
import threading
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from .batching import Combiner, Job

DTYPES = {"float32": torch.float32, "float16": torch.float16}


class Item(Job):
    """Một văn bản (hoặc một cặp) đã tách token, đang chờ tới lượt chạy mô hình."""

    def __init__(self, encoding):
        self.encoding, self.out = encoding, None


class Model:
    def __init__(self, spec, device, kind):
        self.path, self.device = Path(spec["path"]), device
        self.max_length, self.batch = int(spec["max_length"]), int(spec.get("batch", 1))
        if self.max_length < 1 or self.batch < 1:
            raise ValueError("max_length và batch phải từ 1")
        dtype = spec.get("dtype", "float32")
        if dtype not in DTYPES:
            raise ValueError(f"dtype phải là một trong {sorted(DTYPES)}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        self.tokenizer_lock = threading.Lock()      # tokenizer nhanh không cho hai luồng dùng cùng lúc
        self.model = kind.from_pretrained(self.path, local_files_only=True, use_safetensors=True,
                                          dtype=DTYPES[dtype]).to(device).eval()
        # các việc đến cùng lúc (nhiều agent) gộp vào chung một lượt chạy, tối đa `batch`
        self.combiner = Combiner(threading.Lock(), self._run, self.batch)
        # chạy thử lượt lớn nhất: lỗi cấu hình hoặc thiếu bộ nhớ lộ ra lúc khởi động, và bộ nhớ đỉnh đã được giữ
        # trước khi CSDL tính hạn mức card từ phần còn trống
        longest = self.tokenizer("a " * self.max_length, truncation=True, max_length=self.max_length)
        self._run([Item(longest) for _ in range(self.batch)])

    def tokenize(self, first, second=None):
        """(danh sách token của từng văn bản hoặc cặp, số bị cắt còn max_length)."""
        if not first:
            return [], 0
        with self.tokenizer_lock:
            full = self.tokenizer(first, second, verbose=False)
            out = [{key: full[key][i] for key in full} for i in range(len(first))]
            cut = [i for i, e in enumerate(out) if len(e["input_ids"]) > self.max_length]
            if cut:
                short = self.tokenizer([first[i] for i in cut], second and [second[i] for i in cut],
                                       truncation=True, max_length=self.max_length)
                for j, i in enumerate(cut):
                    out[i] = {key: short[key][j] for key in short}
        return out, len(cut)

    def run(self, encodings):
        items = [Item(e) for e in encodings]
        order = sorted(items, key=lambda it: len(it.encoding["input_ids"]))     # dài gần nhau đi chung: ít đệm
        for lo in range(0, len(order), self.batch):     # nộp từng lượt để câu hỏi của người khác chen vào được
            self.combiner.submit(order[lo:lo + self.batch])
        return [it.out for it in items]

    def _run(self, items):
        with self.tokenizer_lock:
            inputs = self.tokenizer.pad([it.encoding for it in items], padding_side="right", return_tensors="pt",
                                        verbose=False)
        inputs = inputs.to(self.device)
        with torch.inference_mode():
            out = self.output(self.model(**inputs), inputs["attention_mask"])
        for item, row in zip(items, out.float().cpu().numpy()):
            item.out = row


class Embedder(Model):
    def __init__(self, spec, device):
        self.pooling = spec.get("pooling")
        if self.pooling not in ("mean", "cls"):
            raise ValueError('models.embed.pooling phải là "mean" hoặc "cls" (xem tài liệu của mô hình)')
        self.query_prefix, self.passage_prefix = spec.get("query_prefix", ""), spec.get("passage_prefix", "")
        super().__init__(spec, device, AutoModel)
        self.dim = int(self.model.config.hidden_size)
        self.fingerprint = self._fingerprint()

    def _fingerprint(self):
        """Đổi khi tệp mô hình hoặc cách tạo vector cho đoạn văn đổi: hai dấu khác nhau thì không trộn vector."""
        h = hashlib.sha256(repr((self.pooling, self.passage_prefix, self.max_length)).encode())
        for p in sorted(p for p in self.path.iterdir() if p.suffix in (".safetensors", ".json", ".model")):
            with open(p, "rb") as f:
                h.update(p.name.encode() + hashlib.file_digest(f, "sha256").digest())
        return h.hexdigest()[:32]

    def output(self, result, mask):
        hidden = result.last_hidden_state.float()
        if self.pooling == "cls":
            v = hidden[:, 0]
        else:
            v = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        return torch.nn.functional.normalize(v, dim=1)

    def encode(self, texts, query):
        """(vector đã chuẩn hoá float32 [n, dim], số văn bản bị cắt ngắn)."""
        prefix = self.query_prefix if query else self.passage_prefix
        encodings, truncated = self.tokenize([prefix + t for t in texts])
        rows = self.run(encodings)
        return np.stack(rows) if rows else np.empty((0, self.dim), np.float32), truncated


class Reranker(Model):
    def __init__(self, spec, device):
        super().__init__(spec, device, AutoModelForSequenceClassification)
        if self.model.config.num_labels != 1:
            raise ValueError("mô hình xếp hạng lại phải cho đúng một điểm cho mỗi cặp")

    def output(self, result, mask):
        return result.logits[:, 0]

    def encode(self, queries, passages):
        """(điểm float32 [n] của từng cặp, càng cao càng liên quan; số cặp bị cắt ngắn)."""
        encodings, truncated = self.tokenize(list(queries), list(passages))
        return np.array(self.run(encodings), np.float32), truncated


def load(spec, gpu):
    """spec: mục "models" của cấu hình; gpu: số thứ tự card như CSDL (None: chạy trên CPU)."""
    device = "cpu" if gpu is None else f"cuda:{int(gpu)}"
    return (Embedder(spec["embed"], device) if "embed" in spec else None,
            Reranker(spec["rerank"], device) if "rerank" in spec else None)
