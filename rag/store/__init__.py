"""Store factory. Swap backends via RAG_STORE_BACKEND env (chroma|pgvector)."""
from .base import VectorStore
from .chroma_store import ChromaStore
from .. import config

_store: VectorStore | None = None


def get_store() -> VectorStore:
    """Single shared store, chosen by config.STORE_BACKEND."""
    global _store
    if _store is None:
        if config.STORE_BACKEND == "pgvector":
            from .pgvector_store import PgvectorStore
            _store = PgvectorStore()
        else:
            _store = ChromaStore()
    return _store


__all__ = ["VectorStore", "ChromaStore", "get_store"]
