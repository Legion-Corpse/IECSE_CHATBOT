"""JSON-file FacultyStore — dev/demo only. Backend replaces with Postgres.

Keyed by normalized-name (models.normalize_name). upsert merges fill-missing so the
same professor appearing in several documents converges to one record with unioned
provenance. Mirrors catalog.py / memory/json_store.py.
"""
from __future__ import annotations
import json
from difflib import SequenceMatcher

from .base import FacultyStore
from .. import config
from ..models import Faculty, normalize_name


class JsonFacultyStore(FacultyStore):
    def __init__(self, path=None):
        self.path = path or config.FACULTY_PATH
        self._db: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                self._db = json.loads(self.path.read_text(encoding="utf-8") or "{}")
            except (json.JSONDecodeError, OSError):
                self._db = {}   # empty/corrupt -> start fresh

    def _save(self) -> None:
        from ..utils import atomic_write_json
        atomic_write_json(self.path, self._db)

    def upsert(self, rec: Faculty) -> None:
        if not rec.key:
            return
        existing = self._db.get(rec.key)
        if existing:
            cur = Faculty(**existing)
            cur.merge(rec)
            self._db[rec.key] = cur.to_dict()
        else:
            self._db[rec.key] = rec.to_dict()
        self._save()

    def get(self, key: str) -> Faculty | None:
        raw = self._db.get(normalize_name(key)) or self._db.get(key)
        return Faculty(**raw) if raw else None

    def search(self, name: str, k: int = 5) -> list[tuple[Faculty, float]]:
        q = normalize_name(name)
        if not q:
            return []
        scored: list[tuple[Faculty, float]] = []
        for raw in self._db.values():
            rec = Faculty(**raw)
            score = self._name_score(q, rec.key)
            if score > 0:
                scored.append((rec, score))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:k]

    @staticmethod
    def _name_score(q: str, key: str) -> float:
        """Token-aware fuzzy score. Full-substring match (query is part of the name,
        e.g. last name only) scores high; otherwise SequenceMatcher ratio."""
        if not key:
            return 0.0
        qt, kt = set(q.split()), set(key.split())
        if qt and qt <= kt:                 # every query token present in the name
            return 0.9 + 0.1 * (len(qt) / len(kt))
        return SequenceMatcher(None, q, key).ratio()

    def all(self) -> list[Faculty]:
        return [Faculty(**raw) for raw in self._db.values()]

    def drop_doc(self, doc_id: str) -> None:
        changed = False
        for key in list(self._db):
            rec = Faculty(**self._db[key])
            before = len(rec.sources)
            rec.drop_source(doc_id)
            if len(rec.sources) != before:
                changed = True
                if rec.sources:
                    self._db[key] = rec.to_dict()
                else:
                    del self._db[key]       # no source left -> record gone
        if changed:
            self._save()


_store: FacultyStore | None = None


def get_faculty_store() -> FacultyStore:
    """Active faculty store. JSON for dev; swap the constructor for a PG impl later."""
    global _store
    if _store is None:
        _store = JsonFacultyStore()
    return _store
