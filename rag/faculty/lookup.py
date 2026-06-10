"""Resolve a faculty-attribute question against the structured store.

No embeddings — fuzzy name match via the store (difflib). Detects which field the
user asked for (email / cabin / position / research) and answers from the record.
Returns a status the caller (retrieve/answer.py) routes on; a miss signals RAG fallback.
"""

from __future__ import annotations

import re
from typing import Any

from .. import config
from .store import get_faculty_store

_FIELD_WORDS = {
    "email": ("email", "e-mail", "mail", "contact"),
    "cabin": ("cabin", "room", "office", "where", "sit", "located", "location"),
    "position": ("position", "designation", "role", "title", "scale", "post"),
    "research": ("research", "interests", "area", "scholar", "publications", "profile"),
}
_STOP = re.compile(
    r"\b(what|whats|what's|is|are|the|of|for|me|tell|give|find|show|please|"
    r"email|e-mail|mail|contact|cabin|room|office|where|does|sit|located|location|"
    r"position|designation|role|title|scale|post|research|interests|area|scholar|"
    r"publications|profile|who|how|can|i|reach|a|an|to|do|department|dept|prof|"
    r"professor|dr|mr|mrs|ms|number|details|detail)\b",
    re.I,
)


def detect_field(query: str) -> str | None:
    q = query.lower()
    for field, words in _FIELD_WORDS.items():
        if any(w in q for w in words):
            return field
    return None


def _candidate_name(query: str) -> str:
    s = re.sub(r"'s\b|’s\b", " ", query)  # drop possessive 's ("Mehta's" -> "Mehta")
    s = _STOP.sub(" ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    toks = [t for t in s.split() if len(t) > 1]  # drop stray single chars
    return " ".join(toks).strip()


def _format(rec, field: str | None) -> str:
    bits = []
    if rec.position:
        bits.append(rec.position)
    line = f"**{rec.name}**" + (f" - {', '.join(bits)}" if bits else "")
    detail = {
        "email": ("Email", rec.email),
        "cabin": ("Cabin", rec.cabin),
        "position": ("Designation", rec.position),
        "research": ("Research", ", ".join(rec.research_links)),
    }
    if field and field in detail:
        label, val = detail[field]
        if val:
            return f"{line}\n{label}: {val}"
        return (
            f"{line}\nI don't have the {label.lower()} on record for them — "
            "it wasn't in the ingested documents."
        )
    known = [
        f"{lbl}: {v}"
        for lbl, v in (
            ("Designation", rec.position),
            ("Email", rec.email),
            ("Cabin", rec.cabin),
            ("Research", ", ".join(rec.research_links)),
        )
        if v
    ]
    return line + ("\n" + "\n".join(known) if known else "")


def _role_lookup(query: str, store) -> dict[str, Any] | None:
    """Resolve role-based queries ("who is the HOD?") by matching role words
    against stored positions — no name needed."""
    q = query.lower()
    role = next((r for r in config.FACULTY_ROLE_WORDS if r in q), None)
    if not role:
        return None
    matches = [r for r in store.all()
               if any(w in r.position.lower() for w in config.FACULTY_ROLE_WORDS)]
    if not matches:
        return None
    rec = matches[0]
    return {"status": "found", "answer": _format(rec, detect_field(query)),
            "faculty": rec.to_dict(), "sources": rec.sources}


def lookup(query: str) -> dict[str, Any]:
    """Returns one of:
    {"status": "found",     "answer": str, "faculty": {...}, "sources": [...]}
    {"status": "ambiguous", "answer": str, "options": [{...}, ...]}
    {"status": "none"}    -> caller falls back to RAG
    """
    store = get_faculty_store()

    by_role = _role_lookup(query, store)
    if by_role:
        return by_role

    name = _candidate_name(query)
    if not name:
        return {"status": "none"}

    hits = store.search(name, k=5)
    hits = [(r, s) for r, s in hits if s >= config.FACULTY_FUZZY_MIN]
    if not hits:
        return {"status": "none"}

    field = detect_field(query)
    top, top_score = hits[0]
    if len(hits) == 1 or (top_score - hits[1][1]) > config.FACULTY_AMBIG_MARGIN:
        return {
            "status": "found",
            "answer": _format(top, field),
            "faculty": top.to_dict(),
            "sources": top.sources,
        }

    lines = ["I found a few people matching that — which one?"]
    options = []
    for rec, _ in hits[:4]:
        lines.append(f"  • {rec.name}" + (f" ({rec.position})" if rec.position else ""))
        options.append(rec.to_dict())
    return {"status": "ambiguous", "answer": "\n".join(lines), "options": options}
