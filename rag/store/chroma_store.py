"""Chroma implementation of VectorStore (DEV default).

We pass embeddings explicitly (embedding_function=None) so the store stays
dumb — embedding lives in rag.ingest.embedder. Chroma returns L2 distance on
normalized vectors; we convert to cosine similarity in [0,1]-ish.
"""
from __future__ import annotations
import logging
from typing import Any

import chromadb

from .base import VectorStore
from .. import config

logger = logging.getLogger("rag")


class ChromaStore(VectorStore):
    def __init__(self, path: str | None = None):
        self.client = chromadb.PersistentClient(path=str(path or config.STORE_DIR))
        self._cols: dict[str, Any] = {}

    def _col(self, name: str):
        if name not in self._cols:
            self._cols[name] = self.client.get_or_create_collection(
                name=name, metadata={"hnsw:space": "cosine"}
            )
        return self._cols[name]

    def add(self, collection, ids, embeddings, documents, metadatas) -> None:
        if not ids:
            return
        col = self._col(collection)
        bs = config.STORE_BATCH_SIZE
        # batch to stay under Chroma's max batch size (large PDFs => 1000s of chunks)
        for start in range(0, len(ids), bs):
            end = start + bs
            col.upsert(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )

    def query(self, collection, embedding, k, where=None) -> list[dict[str, Any]]:
        col = self._col(collection)
        if col.count() == 0:
            return []
        res = col.query(
            query_embeddings=[embedding],
            n_results=min(k, col.count()),
            where=where or None,
            include=["documents", "metadatas", "distances"],
        )
        out = []
        for i in range(len(res["ids"][0])):
            dist = res["distances"][0][i]          # cosine distance = 1 - cosine sim
            out.append({
                "id": res["ids"][0][i],
                "document": res["documents"][0][i],
                "metadata": res["metadatas"][0][i],
                "score": 1.0 - dist,               # cosine similarity
            })
        return out

    def delete_doc(self, doc_id: str) -> None:
        for name in (config.CHUNKS_COLLECTION, config.CARDS_COLLECTION):
            try:
                self._col(name).delete(where={"doc_id": doc_id})
            except Exception:
                logger.debug("delete_doc failed (collection=%s, doc_id=%s)", name, doc_id,
                             exc_info=True)

    def count(self, collection: str) -> int:
        return self._col(collection).count()

    def all_documents(self, collection: str) -> list[dict[str, Any]]:
        res = self._col(collection).get(include=["documents", "metadatas"])
        return [
            {"id": res["ids"][i], "document": res["documents"][i],
             "metadata": res["metadatas"][i]}
            for i in range(len(res["ids"]))
        ]
