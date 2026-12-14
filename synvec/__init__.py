"""SynVec: CSDL vector bền (SQLite) với chỉ mục 8 bit trên card (nhân SynBit). Xem README.md."""
from .collection import BadRequest, Collection, Unavailable
from .database import Database

__all__ = ["BadRequest", "Collection", "Database", "Unavailable"]
