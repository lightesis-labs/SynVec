"""Tìm thư viện SynBit: bản đã cài; muốn dùng mã nguồn SynBit thì đặt SYNBIT_ROOT, hoặc để thư mục SynBit
nằm cạnh thư mục SynVec."""
import importlib.util
import os
import sys
from pathlib import Path

root = os.environ.get("SYNBIT_ROOT")
if root is None and importlib.util.find_spec("synbit") is None:
    root = Path(__file__).resolve().parents[2] / "SynBit"
if root is not None:
    root = Path(root).resolve()
    if not (root / "synbit").is_dir():
        raise ImportError(f"Không thấy SynBit ở {root}; cài gói synbit hoặc đặt biến môi trường SYNBIT_ROOT")
    if str(root) not in sys.path:
        # thêm vào CUỐI: gốc SynBit có tệp tên chung (kernels.py) sẽ che gói đã cài cùng tên (transformers cần kernels)
        sys.path.append(str(root))
