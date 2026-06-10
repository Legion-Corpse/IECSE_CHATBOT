"""Storage-agnostic faculty store interface.

Dev = JSON file. Prod = the Faculty table in DATABASE DESIGN.txt §5 (backend wires
Postgres later) — implement this same interface and swap it into get_faculty_store().
Ingest/retrieve code never imports a concrete store directly.
"""
from __future__ import annotations
from abc import ABC, abstractmethod

from ..models import Faculty


class FacultyStore(ABC):
    @abstractmethod
    def upsert(self, rec: Faculty) -> None:
        """Insert or merge a record (by normalized-name key)."""

    @abstractmethod
    def get(self, key: str) -> Faculty | None:
        """Exact fetch by normalized-name key."""

    @abstractmethod
    def search(self, name: str, k: int = 5) -> list[tuple[Faculty, float]]:
        """Fuzzy name match -> up to k (record, score in [0,1]) sorted best-first."""

    @abstractmethod
    def all(self) -> list[Faculty]:
        ...

    @abstractmethod
    def drop_doc(self, doc_id: str) -> None:
        """Remove a document's contributions (used on re-ingest for idempotency).
        Records left with no sources are deleted."""
