"""Faculty knowledge: structured records extracted from ingested documents.

Write-time extraction — a document is analyzed once at ingest and faculty facts
(name -> position, email, cabin, research links) are written to a structured store.
Lookups at query time hit the store (exact, O(1)), never re-read the PDFs.

Public surface used by the rest of the library:
    get_faculty_store()  -> the active FacultyStore (dev JSON; backend swaps to PG)
    extract(...)         -> records from one document's content
    lookup(query)        -> resolve a faculty-attribute question
"""
from .store import get_faculty_store
from .extractor import extract
from .lookup import lookup

__all__ = ["get_faculty_store", "extract", "lookup"]
