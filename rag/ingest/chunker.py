"""Split page text into overlapping chunks.

Self-contained recursive character splitter (chunks <= CHUNK_SIZE, finer
separators on overflow, character overlap between adjacent chunks). Deliberately
no `langchain_text_splitters` dependency — its __init__ eagerly imports a
sentence-transformers splitter, which pulls torch and breaks the no-torch default.
"""
from __future__ import annotations

from .. import config

# tried in order: paragraph -> line -> sentence -> clause -> word -> char
_SEPARATORS = ["\n\n", "\n", ". ", "; ", ", ", " ", ""]


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    """Recursively split into pieces <= size, using the first separator present and
    falling back to finer ones (finally individual characters)."""
    if len(text) <= size:
        return [text] if text.strip() else []

    sep, rest = "", [""]
    for i, s in enumerate(seps):
        if s == "":
            break
        if s in text:
            sep, rest = s, seps[i + 1:]
            break

    parts = text.split(sep) if sep else list(text)
    pieces: list[str] = []
    buf = ""
    for part in parts:
        unit = part + sep
        if len(unit) > size:                 # a single unit too big -> recurse finer
            if buf:
                pieces.append(buf)
                buf = ""
            pieces.extend(_split(unit, size, rest or [""]))
        elif len(buf) + len(unit) <= size:
            buf += unit
        else:
            if buf:
                pieces.append(buf)
            buf = unit
    if buf:
        pieces.append(buf)
    return pieces


def _with_overlap(pieces: list[str], overlap: int) -> list[str]:
    """Prepend the tail of the previous piece to each chunk for context continuity."""
    cleaned = [p.strip() for p in pieces if p.strip()]
    if overlap <= 0 or len(cleaned) <= 1:
        return cleaned
    out = [cleaned[0]]
    for prev, cur in zip(cleaned, cleaned[1:]):
        out.append((prev[-overlap:] + " " + cur).strip())
    return out


def chunk_pages(pages: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """[(page_text, page_no)] -> [(chunk_text, page_no)]."""
    out: list[tuple[str, int]] = []
    for text, page_no in pages:
        pieces = _split(text, config.CHUNK_SIZE, _SEPARATORS)
        for piece in _with_overlap(pieces, config.CHUNK_OVERLAP):
            if piece:
                out.append((piece, page_no))
    return out
