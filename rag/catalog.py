"""Document registry — the list of returnable files + their metadata.

JSON-backed for dev; backend swaps to the prod `documents` table later. Cards
(for semantic doc lookup) live in the vector store; this file is the source of
truth for metadata + file location.
"""
from __future__ import annotations
import json

from . import config
from .models import Document


def _load_raw() -> dict[str, dict]:
    if config.CATALOG_PATH.exists():
        try:
            return json.loads(config.CATALOG_PATH.read_text(encoding="utf-8") or "{}")
        except (json.JSONDecodeError, OSError):
            return {}   # empty/corrupt (e.g. killed mid-write) -> treat as empty
    return {}


def _save_raw(data: dict[str, dict]) -> None:
    from .utils import atomic_write_json
    atomic_write_json(config.CATALOG_PATH, data)


def all_documents() -> list[Document]:
    return [Document(**d) for d in _load_raw().values()]


def get(doc_id: str) -> Document | None:
    raw = _load_raw().get(doc_id)
    return Document(**raw) if raw else None


def upsert(doc: Document) -> None:
    data = _load_raw()
    data[doc.id] = doc.to_dict()
    _save_raw(data)


def delete(doc_id: str) -> None:
    data = _load_raw()
    data.pop(doc_id, None)
    _save_raw(data)
