"""Self-contained Okapi BM25 over the whole chunk corpus (stdlib-only).

Sparse recall for exact terms (course codes, rare names) that dense retrieval
misses. Index is built lazily in memory from store.all_documents() and
invalidated on every ingest(); dept-scale corpora make this cheap.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .. import config
from ..store import get_store

_K1 = 1.5
_B = 0.75

_index: dict[str, Any] | None = None


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def invalidate() -> None:
    """Drop the in-memory index; next query rebuilds from the store."""
    global _index
    _index = None


def _build() -> dict[str, Any]:
    records = get_store().all_documents(config.CHUNKS_COLLECTION)
    docs = [_tokens(r["document"]) for r in records]
    n = len(docs)
    df: dict[str, int] = {}
    for toks in docs:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    avgdl = (sum(len(d) for d in docs) / n) if n else 0.0
    return {"records": records, "docs": docs, "df": df, "n": n, "avgdl": avgdl}


def _get_index() -> dict[str, Any]:
    global _index
    if _index is None:
        _index = _build()
    return _index


def search(query: str, k: int) -> list[dict[str, Any]]:
    """Top-k corpus records by BM25: [{id, document, metadata, bm25}]. Empty list
    when the corpus or query has no usable tokens."""
    idx = _get_index()
    n = idx["n"]
    if n == 0:
        return []
    q_toks = [t for t in _tokens(query) if t in idx["df"]]
    if not q_toks:
        return []

    scores = [0.0] * n
    for t in q_toks:
        idf = math.log(1 + (n - idx["df"][t] + 0.5) / (idx["df"][t] + 0.5))
        for i, toks in enumerate(idx["docs"]):
            tf = toks.count(t)
            if tf == 0:
                continue
            dl = len(toks)
            denom = tf + _K1 * (1 - _B + _B * dl / (idx["avgdl"] or 1.0))
            scores[i] += idf * tf * (_K1 + 1) / denom

    ranked = sorted(range(n), key=lambda i: scores[i], reverse=True)[:k]
    return [
        {**idx["records"][i], "bm25": scores[i]}
        for i in ranked if scores[i] > 0
    ]
