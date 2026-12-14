"""Tìm thư mục SynBit (thư viện nhân card). Đặt biến môi trường SYNBIT_ROOT nếu không ở H:/SynBit."""
import os
import sys
from pathlib import Path

SYNBIT = Path(os.environ.get("SYNBIT_ROOT", "H:/SynBit")).resolve()
if not (SYNBIT / "synbit").is_dir():
    raise ImportError(f"Không thấy SynBit ở {SYNBIT}; đặt biến môi trường SYNBIT_ROOT")
if str(SYNBIT) not in sys.path:
    # thêm vào CUỐI: gốc SynBit có tệp tên chung (kernels.py) sẽ che mất gói đã cài cùng tên (transformers cần gói kernels)
    sys.path.append(str(SYNBIT))
