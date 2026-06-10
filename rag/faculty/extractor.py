"""Extract Faculty records from one document's content, at ingest time.

Two free passes:
  1. Table pass  — deterministic, no LLM. Faculty-looking tables (header matches
     config alias lists) are mapped column->field. Reliable for directory tables.
  2. Prose pass  — gated LLM. If the doc looks faculty-ish, ask the existing free
     provider chain (router.complete) for a strict JSON array of records. Catches
     faculty written as prose. Never crashes ingest: any parse failure is skipped.

Both passes return Faculty records; the store merges duplicates by normalized name.
"""
from __future__ import annotations
import json
import logging
import re

from .. import config
from ..models import Faculty

logger = logging.getLogger("rag")

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def _md_rows(md: str) -> list[list[str]]:
    """Parse a markdown table (as produced by loaders._table_to_markdown) back to
    rows, dropping the `---` separator line."""
    rows: list[list[str]] = []
    for line in md.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(set(c) <= {"-", ":", ""} for c in cells):   # separator row
            continue
        rows.append(cells)
    return rows


def _col_map(header: list[str]) -> dict[str, int]:
    """Map field-name -> column index using config alias lists."""
    aliases = {
        "name": config.FACULTY_NAME_HEADERS,
        "email": config.FACULTY_EMAIL_HEADERS,
        "position": config.FACULTY_POSITION_HEADERS,
        "cabin": config.FACULTY_CABIN_HEADERS,
        "research": config.FACULTY_RESEARCH_HEADERS,
    }
    out: dict[str, int] = {}
    for i, cell in enumerate(header):
        h = cell.strip().lower()
        for field, names in aliases.items():
            if field not in out and h in names:
                out[field] = i
    return out


def _from_tables(tables: list[tuple[str, int]], doc_id: str) -> list[Faculty]:
    recs: list[Faculty] = []
    for md, page in tables:
        rows = _md_rows(md)
        if len(rows) < 2:
            continue
        cmap = _col_map(rows[0])
        if "name" not in cmap:           # not a faculty table
            continue
        for row in rows[1:]:
            def cell(field: str) -> str:
                i = cmap.get(field, -1)
                return row[i].strip() if 0 <= i < len(row) else ""
            name = cell("name")
            if not name:
                continue
            research = cell("research")
            recs.append(Faculty.make(
                name,
                position=cell("position"),
                email=cell("email"),
                cabin=cell("cabin"),
                research_links=[research] if research else [],
                sources=[{"doc_id": doc_id, "page": page, "via": "table"}],
            ))
    return recs


_PROSE_PROMPT = (
    "Extract faculty/staff members mentioned in the text below. Return ONLY a JSON "
    "array (no prose, no markdown fences). Each item: "
    '{"name": str, "position": str, "email": str, "cabin": str, "research_links": [str]}. '
    "Use an empty string or empty list when a field is absent. Do NOT invent emails or "
    "values not present in the text. If there are no people, return [].\n\nTEXT:\n"
)


def _parse_json_array(text: str) -> list[dict]:
    """Best-effort JSON-array parse: strip code fences, slice to the outermost []."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.MULTILINE).strip()
    start, end = t.find("["), t.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(t[start:end + 1])
        return data if isinstance(data, list) else []
    except Exception:
        logger.debug("faculty prose JSON parse failed", exc_info=True)
        return []


def _from_prose(full_text: str, doc_id: str, page: int) -> list[Faculty]:
    n_emails = len(set(_EMAIL_RE.findall(full_text)))
    looks_faculty = n_emails >= config.FACULTY_MIN_EMAILS or \
        re.search(r"\b(faculty|professor|lecturer|assistant prof|associate prof)\b",
                  full_text, re.I)
    if not looks_faculty:
        return []
    from ..retrieve import router
    out = router.complete(_PROSE_PROMPT + full_text[:6000])
    if not out:
        return []
    recs: list[Faculty] = []
    for item in _parse_json_array(out):
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        links = item.get("research_links") or []
        if isinstance(links, str):
            links = [links]
        recs.append(Faculty.make(
            name,
            position=str(item.get("position", "")).strip(),
            email=str(item.get("email", "")).strip(),
            cabin=str(item.get("cabin", "")).strip(),
            research_links=[str(x).strip() for x in links if str(x).strip()],
            sources=[{"doc_id": doc_id, "page": page, "via": "prose"}],
        ))
    return recs


def extract(doc_id: str, pages: list[tuple[str, int]],
            tables: list[tuple[str, int]]) -> list[Faculty]:
    """All faculty records derivable from one document.
    pages  : [(page_text, page_no)] full page text (prose pass + heuristic).
    tables : [(markdown_table, page_no)] from extract_tables / structured loaders.
    """
    # PDF tables (from extract_tables) + markdown tables embedded in page text
    # (csv/xlsx/docx structured loaders emit markdown; prose PDFs have no `|` lines).
    recs = _from_tables(tables, doc_id) + _from_tables(pages, doc_id)
    if config.EXTRACT_FACULTY and pages:
        full = "\n".join(t for t, _ in pages)
        recs += _from_prose(full, doc_id, pages[0][1])
    return recs
