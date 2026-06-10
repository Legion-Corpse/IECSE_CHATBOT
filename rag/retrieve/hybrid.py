"""QA retrieval: dense vector + sparse keyword, merged by RRF.

Dense handles paraphrase; sparse (BM25) catches exact terms (course codes,
names) dense can miss entirely. RAG_USE_BM25=0 falls back to a lightweight
token-overlap reorder of the dense pool instead.
"""
from __future__ import annotations
import re
from typing import Any

from .. import config
from ..store import get_store
from ..ingest.embedder import embed_text

_RRF_K = 60


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _rrf(rankings: list[list[str]]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank + 1)
    return scores


def retrieve(query: str, k: int = config.QA_FETCH_K) -> list[dict[str, Any]]:
    """Return RRF-fused candidate chunks: [{id, document, metadata, score}].

    BM25-only hits (chunks dense never saw) get config.BM25_ONLY_SIM as their
    score so they pass the QA_MIN_SIM filter without outranking dense hits."""
    store = get_store()
    dense = store.query(config.CHUNKS_COLLECTION, embed_text(query), k=k)

    by_id = {h["id"]: h for h in dense}
    dense_rank = [h["id"] for h in dense]

    if config.USE_BM25:
        from . import bm25
        sparse_hits = bm25.search(query, k)
        sparse_rank = [h["id"] for h in sparse_hits]
        for h in sparse_hits:
            if h["id"] not in by_id:
                by_id[h["id"]] = {"id": h["id"], "document": h["document"],
                                  "metadata": h["metadata"],
                                  "score": config.BM25_ONLY_SIM}
    else:
        # token-overlap reorder of the dense pool
        q_tok = _tokens(query)
        sparse_rank = sorted(
            by_id.keys(),
            key=lambda cid: len(q_tok & _tokens(by_id[cid]["document"])),
            reverse=True,
        )

    if not by_id:
        return []
    fused = _rrf([dense_rank, sparse_rank])
    order = sorted(by_id.keys(), key=lambda cid: fused.get(cid, 0.0), reverse=True)
    return [by_id[cid] for cid in order]
