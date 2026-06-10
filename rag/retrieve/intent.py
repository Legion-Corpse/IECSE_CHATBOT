"""Classify a query: DOCUMENT_REQUEST, FACULTY_LOOKUP, or QUESTION.

Rule signals decide intent (does the user want a file? a faculty attribute?);
doc_finder / faculty.lookup decide the target. Deterministic and dependency-free.
"""
from __future__ import annotations
import re

DOCUMENT_REQUEST = "DOCUMENT_REQUEST"
QUESTION = "QUESTION"
FACULTY_LOOKUP = "FACULTY_LOOKUP"

# verbs/phrases that mean "hand me the file"
_ACTION = re.compile(
    r"\b(give|send|share|get|provide|download|show|fetch|need|want|"
    r"where can i (get|find|download)|link to|copy of|fill)\b", re.I
)
# nouns that mean "a file/artifact"
_ARTIFACT = re.compile(r"\b(form|forms|circular|circulars|pdf|file|document|"
                       r"attachment|application form|notice|brochure)\b", re.I)
# question framing -> leans QUESTION
_QWORD = re.compile(r"\b(what|how|why|when|who|which|explain|describe|"
                    r"is|are|does|do|can|should|tell me about)\b", re.I)

# faculty lookup: an attribute being asked about a person.
# NB: "scale" intentionally excluded — collides with "grading scale" etc.
_FAC_ATTR = re.compile(r"\b(e-?mail|mail id|contact|cabin|room|office|"
                       r"designation|research profile|research area|research interests)\b", re.I)
# a person reference: a title, or "HOD"/"head of department"
_PERSON = re.compile(r"\b(dr|prof|professor|sir|ma'?am|faculty|hod|"
                     r"head of (the )?department)\b", re.I)
# generic words stripped to see if a name remains (so "X's email" works without a title)
_GENERIC = re.compile(
    r"\b(what|whats|what's|whose|who|is|are|the|of|for|me|to|a|an|my|your|"
    r"tell|give|show|find|please|does|do|can|i|reach|department|dept|office|"
    r"e-?mail|mail|id|contact|cabin|room|designation|position|scale|role|"
    r"title|post|research|profile|interests|number|details?)\b", re.I)


def _has_residual_name(q: str) -> bool:
    """True if a likely name token survives stripping generic/attribute words —
    catches "what is Sneha Kulkarni's designation?" (no title present)."""
    s = _GENERIC.sub(" ", q)
    s = re.sub(r"'s\b|’s\b", " ", s)
    toks = [t for t in re.sub(r"[^\w\s]", " ", s).split() if len(t) > 2]
    return len(toks) >= 1


# role-only queries ("who is the HOD?") need no attribute word
_ROLE = re.compile(r"\b(hod|head of (the )?department)\b", re.I)


def _faculty_signal(q: str) -> bool:
    """Attribute about a person -> a faculty attribute lookup. A title/HOD, or a
    residual name after stripping generic words, qualifies. Role-only queries
    ("who is the HOD?") also qualify. Lookup falls back to RAG on a miss, so
    this leans inclusive."""
    if _ROLE.search(q):
        return True
    return bool(_FAC_ATTR.search(q) and (_PERSON.search(q) or _has_residual_name(q)))


def classify(query: str) -> tuple[str, float]:
    """Return (intent, confidence in [0,1])."""
    q = query.strip()
    has_action = bool(_ACTION.search(q))
    has_artifact = bool(_ARTIFACT.search(q))
    has_qword = bool(_QWORD.search(q))

    if has_action and has_artifact:        # "give me the X form"
        return DOCUMENT_REQUEST, 0.95
    if has_artifact and not has_qword:     # "the bonafide form"
        return DOCUMENT_REQUEST, 0.8
    if has_action and not has_qword:       # "send me the bonafide"
        return DOCUMENT_REQUEST, 0.6
    if _faculty_signal(q):                 # "what is Dr X's email" / "HOD's cabin"
        return FACULTY_LOOKUP, 0.75
    return QUESTION, 0.7 if has_qword else 0.5
