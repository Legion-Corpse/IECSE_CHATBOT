"""Public query entry point. Routes the three query modes:

  DOCUMENT_REQUEST -> doc_finder -> return the file (no LLM).
  FACULTY_LOOKUP   -> structured faculty store (miss falls back to QA).
  QUESTION         -> cache -> hybrid -> rerank -> generate (text + named source).

A file is returned only on an explicit document request; a question answer names
its source but does not include a download link.
"""
from __future__ import annotations
from typing import Any, Iterator

from .. import config, catalog
from . import intent as intent_mod
from . import doc_finder, hybrid, rerank, router, cache


def _qa(query: str, use_cache: bool, history: list[dict] | None = None,
        summary: str = "") -> dict[str, Any]:
    # follow-ups depend on conversation context -> skip the standalone cache
    if history:
        use_cache = False
    if use_cache:
        hit = cache.get(query)
        if hit:
            return {"mode": "question", "answer": hit["answer"],
                    "citations": hit["citations"], "from_cache": True,
                    "provider": "cache", "doc_ids": hit.get("doc_ids", []),
                    "images": hit.get("images", [])}

    candidates = hybrid.retrieve(query)
    candidates = [c for c in candidates if c["score"] >= config.QA_MIN_SIM]
    if not candidates:
        return {"mode": "question",
                "answer": "I couldn't find that in the department documents. "
                          "Try rephrasing, or contact the department office.",
                "citations": [], "from_cache": False,
                "provider": "none", "doc_ids": [], "images": []}

    top = rerank.rerank(query, candidates, config.QA_TOP_K)

    images = [c["metadata"]["image_url"] for c in top
              if c["metadata"].get("modality") == "image" and c["metadata"].get("image_url")]

    gen = router.generate(query, top, history=history, summary=summary, images=images)

    citations, doc_ids = [], []
    for c in top:
        did = c["metadata"].get("doc_id", "")
        doc = catalog.get(did)
        cit = {"doc_id": did, "title": (doc.title if doc else c["metadata"].get("title", "")),
               "page": c["metadata"].get("page", 0), "modality": c["metadata"].get("modality", "text")}
        if cit not in citations:
            citations.append(cit)
        if did and did not in doc_ids:
            doc_ids.append(did)

    result = {"mode": "question", "answer": gen["text"], "citations": citations,
              "from_cache": False, "provider": gen["provider"],
              "doc_ids": doc_ids, "images": images}

    if use_cache and gen["provider"] not in ("extractive", "none"):
        cache.put(query, gen["text"], citations, images=images, doc_ids=doc_ids)
    return result


def _faculty_lookup(query: str, use_cache: bool = True,
                    history: list[dict] | None = None, summary: str = "") -> dict[str, Any]:
    """Answer from the structured faculty store. Miss -> fall back to RAG
    (respecting the caller's cache/history settings)."""
    from ..faculty import lookup as faculty_lookup
    res = faculty_lookup(query)
    if res["status"] == "none":
        return _qa(query, use_cache=use_cache, history=history, summary=summary)
    fac = res.get("faculty") or {}
    citations = []
    for s in res.get("sources", []):
        did = s.get("doc_id", "")
        doc = catalog.get(did)
        citations.append({"doc_id": did,
                          "title": doc.title if doc else fac.get("name", ""),
                          "page": s.get("page", 0), "modality": "faculty"})
    return {"mode": "faculty", "answer": res["answer"],
            "faculty": fac if res["status"] == "found" else None,
            "options": res.get("options", []), "citations": citations,
            "from_cache": False, "provider": "faculty",
            "doc_ids": [c["doc_id"] for c in citations], "images": []}


def _doc_request(query: str) -> dict[str, Any]:
    res = doc_finder.find(query)
    if res["status"] == "found":
        d = res["document"]
        # prefer served URL, then stored file, then external drive link
        ref = d.get("file_url") or d.get("file_path") or d.get("drive_link") \
            or f"(file: {d.get('filename','')})"
        return {"mode": "document", "answer": f"Here is **{d['title']}**: {ref}",
                "document": d, "options": [], "citations": [], "from_cache": False,
                "provider": "doc_finder", "doc_ids": [d["doc_id"]], "images": []}
    if res["status"] == "ambiguous":
        lines = ["I found a few matching documents — which one?"]
        for i, d in enumerate(res["options"], 1):
            lines.append(f"  {i}. {d['title']} ({d['category']})")
        return {"mode": "document", "answer": "\n".join(lines),
                "document": None, "options": res["options"], "citations": [],
                "from_cache": False, "provider": "doc_finder",
                "doc_ids": [d["doc_id"] for d in res["options"]], "images": []}
    return _qa(query, use_cache=True)  # no file matched -> answer as a question


_CONDENSE_PROMPT = (
    "Rewrite the user's follow-up message as ONE standalone question, resolving "
    "pronouns and references using the conversation. Return ONLY the rewritten "
    "question, nothing else.\n\nCONVERSATION:\n{convo}\n\nFOLLOW-UP: {q}\n\n"
    "STANDALONE QUESTION:"
)


def _condense(query: str, history: list[dict]) -> str:
    """History-aware query rewrite so retrieval/routing see a standalone question
    ("what is her email?" -> "what is Dr Anita Rao's email?"). Generation still
    receives the raw query via history. Free LLM chain; any failure -> raw query."""
    if not config.CONDENSE or len(query.split()) > config.CONDENSE_MAX_WORDS:
        return query
    convo = "\n".join(
        f"{'User' if m.get('role') == 'user' else 'Assistant'}: {m.get('content', '')[:300]}"
        for m in history[-config.MEMORY_WINDOW:]
    )
    out = router.complete(_CONDENSE_PROMPT.format(convo=convo, q=query))
    if out:
        out = out.strip().splitlines()[0].strip()
        if 0 < len(out) < 300:
            return out
    return query


def answer(query: str, history: list[dict] | None = None, *,
           summary: str = "", use_cache: bool = True) -> dict[str, Any]:
    """Answer a query.

    history : optional [{role, content}] recent turns (caller owns storage).
    summary : optional rolling conversation summary (caller owns storage).

    Returns: {mode, answer, citations, doc_ids, from_cache, provider, images}
             (+ document/options in document mode).
    """
    query = (query or "").strip()
    if not query:
        return {"mode": "question", "answer": "Ask me something.", "citations": [],
                "from_cache": False, "provider": "none", "doc_ids": [], "images": []}

    # follow-ups: rewrite into a standalone question for routing + retrieval
    routed = _condense(query, history) if history else query

    kind, _ = intent_mod.classify(routed)
    if kind == intent_mod.DOCUMENT_REQUEST:
        return _doc_request(routed)
    if kind == intent_mod.FACULTY_LOOKUP:
        return _faculty_lookup(routed, use_cache=use_cache, history=history, summary=summary)
    return _qa(routed, use_cache=use_cache, history=history, summary=summary)


def answer_stream(query: str, history: list[dict] | None = None,
                  summary: str = "") -> Iterator[str]:
    """Streaming entry point. Currently yields the full answer once; replace with
    a token stream when the provider call is made streaming."""
    yield answer(query, history, summary=summary)["answer"]
