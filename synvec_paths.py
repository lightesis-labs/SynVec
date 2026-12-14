"""Đường dẫn dùng chung của SynVec: tìm thư mục SynBit (thư viện, mã nén 1 triệu vector, dữ liệu).

Đặt biến môi trường SYNBIT_ROOT nếu SynBit không nằm ở H:/SynBit.
"""
import os
import sys
from pathlib import Path

SYNBIT = Path(os.environ.get("SYNBIT_ROOT", "H:/SynBit")).resolve()
DATA = SYNBIT / "experiments/quant_1m/data/cohere"
if not (SYNBIT / "synbit").is_dir():
    raise SystemExit(f"Không thấy SynBit ở {SYNBIT}; đặt biến môi trường SYNBIT_ROOT")
if str(SYNBIT) not in sys.path:
    sys.path.append(str(SYNBIT))   # vào cuối, như synvec/paths.py
