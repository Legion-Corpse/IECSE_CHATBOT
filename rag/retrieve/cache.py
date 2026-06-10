"""Semantic answer cache. Near-duplicate questions reuse a stored answer and skip
the LLM. Dev = JSON file + in-memory cosine scan; prod swaps to a pgvector table
behind the same get/put interface.
"""
from __future__ import annotations
import json
from typing import Any

from .. import config
from ..ingest.embedder import embed_text

_cache: list[dict[str, Any]] | None = None


def _load() -> list[dict[str, Any]]:
    global _cache
    if _cache is None:
        _cache = []
        if config.CACHE_PATH.exists():
            try:
                _cache = json.loads(config.CACHE_PATH.read_text(encoding="utf-8") or "[]")
            except (json.JSONDecodeError, OSError):
                _cache = []   # empty/corrupt -> start fresh
    return _cache


def _save() -> None:
    from ..utils import atomic_write_json
    atomic_write_json(config.CACHE_PATH, _cache, indent=None)


def _cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # vectors are normalized


def get(query: str) -> dict[str, Any] | None:
    cache = _load()
    if not cache:
        return None
    qv = embed_text(query)
    best, best_sim = None, 0.0
    for entry in cache:
        sim = _cos(qv, entry["embedding"])
        if sim > best_sim:
            best, best_sim = entry, sim
    if best and best_sim >= config.CACHE_SIM:
        return {"answer": best["answer"], "citations": best.get("citations", []),
                "images": best.get("images", []), "doc_ids": best.get("doc_ids", [])}
    return None


def put(query: str, answer: str, citations: list[dict[str, Any]],
        images: list[str] | None = None, doc_ids: list[str] | None = None) -> None:
    cache = _load()
    cache.append({
        "question": query,
        "embedding": embed_text(query),
        "answer": answer,
        "citations": citations,
        "images": images or [],
        "doc_ids": doc_ids or [],
    })
    _save()


def clear() -> None:
    """Drop all cached answers. Called on ingest so content changes can't serve
    a stale answer."""
    global _cache
    _cache = []
    try:
        if config.CACHE_PATH.exists():
            config.CACHE_PATH.unlink()
    except Exception:
        pass
