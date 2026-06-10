"""Storage-agnostic vector store interface.

Dev = Chroma. Prod = pgvector (backend wires Supabase later) — implement
this same interface in pgvector_store.py and swap in get_store(). Retrieval
and ingest code never import a concrete store directly.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any


class VectorStore(ABC):
    @abstractmethod
    def add(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Upsert vectors into a named collection."""

    @abstractmethod
    def query(
        self,
        collection: str,
        embedding: list[float],
        k: int,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return up to k nearest: [{id, document, metadata, score}], score=cosine sim (1=identical)."""

    @abstractmethod
    def delete_doc(self, doc_id: str) -> None:
        """Remove all vectors (chunks + card) for a document."""

    @abstractmethod
    def count(self, collection: str) -> int:
        ...

    @abstractmethod
    def all_documents(self, collection: str) -> list[dict[str, Any]]:
        """Enumerate every record in a collection: [{id, document, metadata}].
        Used to build the sparse (BM25) index; dept-scale corpora fit in memory."""
