"""Cross-encoder rerank (bge-reranker). Opt-in via config.USE_RERANK.

When disabled, candidates keep their fused order (no model load).
"""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from typing import Any

from .. import config


@lru_cache(maxsize=1)
def _model():
    CrossEncoder = import_module("sentence_transformers").CrossEncoder
    return CrossEncoder(config.RERANK_MODEL)


def rerank(
    query: str, candidates: list[dict[str, Any]], top_k: int
) -> list[dict[str, Any]]:
    if not candidates:
        return []
    if not config.USE_RERANK:
        return candidates[:top_k]
    pairs = [(query, c["document"]) for c in candidates]
    scores = _model().predict(pairs)
    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)
    return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)[:top_k]
