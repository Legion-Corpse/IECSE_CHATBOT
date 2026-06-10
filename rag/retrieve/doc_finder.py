"""Find the actual PDF to return on a DOCUMENT_REQUEST.

Semantic search over document cards (title+desc+keywords) — robust to
phrasing ("that 75% attendance paper" -> attendance condonation form).
Returns one confident match, a disambiguation list, or nothing.
"""

from __future__ import annotations

from typing import Any

from .. import catalog, config
from ..ingest.embedder import embed_text
from ..store import get_store


def find(query: str) -> dict[str, Any]:
    """
    Returns one of:
      {"status": "found",   "document": {...}, "score": float}
      {"status": "ambiguous","options": [{...}, ...]}
      {"status": "none"}
    """
    store = get_store()
    hits = store.query(config.CARDS_COLLECTION, embed_text(query), k=config.DOC_TOP_K)
    hits = [h for h in hits if h["score"] >= config.DOC_MIN_SIM]
    if not hits:
        return {"status": "none"}

    top = hits[0]
    if len(hits) == 1 or (top["score"] - hits[1]["score"]) > config.DOC_AMBIG_MARGIN:
        doc = catalog.get(top["metadata"]["doc_id"])
        return {
            "status": "found",
            "document": doc.as_return() if doc else None,
            "score": top["score"],
        }

    options = []
    for h in hits:
        doc = catalog.get(h["metadata"]["doc_id"])
        if doc:
            options.append(doc.as_return())
    return {"status": "ambiguous", "options": options}
