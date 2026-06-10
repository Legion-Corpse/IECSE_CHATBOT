"""pgvector implementation of VectorStore (PROD — Supabase/Postgres).

Same interface as ChromaStore, so swapping is just RAG_STORE_BACKEND=pgvector
+ DATABASE_URL. One table holds both collections (chunks + doc_cards),
distinguished by a `collection` column. Cosine distance via `<=>`.
Schema (extension, table, indexes) is created by _ensure_schema() on first use.

Needs: pip install "psycopg[binary]"   (only when using this backend)
"""
from __future__ import annotations
import json
from typing import Any

from .base import VectorStore
from .. import config

_DIM = config.TEXT_EMBED_DIM


def _vec_literal(v: list[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in v) + "]"


class PgvectorStore(VectorStore):
    def __init__(self, dsn: str | None = None, table: str | None = None):
        import psycopg  # lazy: only needed for this backend
        self._psycopg = psycopg
        self.dsn = dsn or config.DATABASE_URL
        if not self.dsn:
            raise RuntimeError("DATABASE_URL not set — required for pgvector backend")
        self.table = table or config.PG_TABLE
        self.conn = psycopg.connect(self.dsn, autocommit=True)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.table} (
                    id          text PRIMARY KEY,
                    collection  text NOT NULL,
                    document    text,
                    embedding   vector({_DIM}),
                    metadata    jsonb DEFAULT '{{}}'::jsonb
                );
            """)
            cur.execute(f"CREATE INDEX IF NOT EXISTS {self.table}_coll_idx "
                        f"ON {self.table} (collection);")
            cur.execute(f"CREATE INDEX IF NOT EXISTS {self.table}_docid_idx "
                        f"ON {self.table} ((metadata->>'doc_id'));")
            # HNSW for fast cosine ANN
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS {self.table}_hnsw_idx
                ON {self.table} USING hnsw (embedding vector_cosine_ops);
            """)

    def add(self, collection, ids, embeddings, documents, metadatas) -> None:
        if not ids:
            return
        rows = [
            (ids[i], collection, documents[i], _vec_literal(embeddings[i]),
             json.dumps(metadatas[i]))
            for i in range(len(ids))
        ]
        sql = (f"INSERT INTO {self.table} (id, collection, document, embedding, metadata) "
               f"VALUES (%s, %s, %s, %s::vector, %s::jsonb) "
               f"ON CONFLICT (id) DO UPDATE SET "
               f"collection=EXCLUDED.collection, document=EXCLUDED.document, "
               f"embedding=EXCLUDED.embedding, metadata=EXCLUDED.metadata;")
        bs = config.STORE_BATCH_SIZE
        with self.conn.cursor() as cur:
            for start in range(0, len(rows), bs):
                cur.executemany(sql, rows[start:start + bs])

    def query(self, collection, embedding, k, where=None) -> list[dict[str, Any]]:
        vec = _vec_literal(embedding)
        sql = (f"SELECT id, document, metadata, 1 - (embedding <=> %s::vector) AS score "
               f"FROM {self.table} WHERE collection = %s")
        params: list[Any] = [vec, collection]
        if where:
            for key, val in where.items():
                sql += " AND metadata->>%s = %s"
                params += [key, str(val)]
        sql += " ORDER BY embedding <=> %s::vector LIMIT %s"
        params += [vec, k]
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            return [
                {"id": r[0], "document": r[1], "metadata": r[2], "score": float(r[3])}
                for r in cur.fetchall()
            ]

    def delete_doc(self, doc_id: str) -> None:
        with self.conn.cursor() as cur:
            cur.execute(f"DELETE FROM {self.table} WHERE metadata->>'doc_id' = %s;", [doc_id])

    def count(self, collection: str) -> int:
        with self.conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM {self.table} WHERE collection = %s;", [collection])
            return cur.fetchone()[0]

    def all_documents(self, collection: str) -> list[dict[str, Any]]:
        with self.conn.cursor() as cur:
            cur.execute(f"SELECT id, document, metadata FROM {self.table} "
                        f"WHERE collection = %s;", [collection])
            return [{"id": r[0], "document": r[1], "metadata": r[2]}
                    for r in cur.fetchall()]
