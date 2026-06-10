"""Core dataclasses shared across ingest and retrieve.

Chunk.metadata field names are the contract for the backend's `chunks` table —
keep them stable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Document:
    """A returnable file + its retrieval card."""

    id: str
    title: str
    description: str = ""
    keywords: list[str] = field(default_factory=list)
    category: str = ""
    filename: str = ""  # stored file in DOCS_DIR
    drive_link: str = ""  # external link (Google Drive etc.)
    file_url: str = ""  # backend-served URL (filled later)
    n_chunks: int = 0

    def card_text(self) -> str:
        """Text embedded for semantic document lookup."""
        kw = ", ".join(self.keywords)
        return f"{self.title}. {self.description}. Category: {self.category}. Keywords: {kw}"

    def as_return(self) -> dict[str, Any]:
        """What gets handed back to the user on a DOCUMENT_REQUEST."""
        from . import config

        local = config.DOCS_DIR / self.filename if self.filename else None
        file_path = str(local) if local and local.exists() else ""
        return {
            "doc_id": self.id,
            "title": self.title,
            "description": self.description,
            "category": self.category,
            "drive_link": self.drive_link,
            "file_url": self.file_url,
            "file_path": file_path,  # actual stored PDF on disk (if ingested with the file)
            "filename": self.filename,
            "has_file": bool(file_path),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Chunk:
    """An answerable unit. metadata mirrors the prod `chunks` table."""

    id: str
    doc_id: str
    content: str
    modality: str = "text"  # text | image | table
    page: int = 0
    image_url: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def flat_meta(self) -> dict[str, Any]:
        """Chroma metadata must be flat scalars."""
        m = {
            "doc_id": self.doc_id,
            "modality": self.modality,
            "page": self.page,
            "image_url": self.image_url,
        }
        for k, v in self.metadata.items():
            if isinstance(v, (str, int, float, bool)):
                m[k] = v
        return m


def normalize_name(name: str) -> str:
    """Normalized lookup key for a person: lowercase, drop titles/punctuation,
    collapse whitespace. 'Dr. Anita Rao' and 'anita  rao' -> 'anita rao'."""
    import re

    s = name.lower()
    s = re.sub(r"\b(dr|prof|professor|mr|mrs|ms|miss|shri|smt)\.?\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class Faculty:
    """A faculty record derived from ingested documents. Fields mirror
    DATABASE DESIGN.txt §5 FACULTY_INFO. `key` is the normalized-name primary id;
    `sources` records which doc/page each fact came from (provenance + citation)."""

    key: str
    name: str
    scale: str = ""
    position: str = ""
    email: str = ""
    research_links: list[str] = field(default_factory=list)
    photo: str = ""
    cabin: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)  # [{doc_id, page}]

    @classmethod
    def make(cls, name: str, **fields: Any) -> "Faculty":
        """Build a record, deriving `key` from the name."""
        fields.pop("key", None)
        return cls(key=normalize_name(name), name=name.strip(), **fields)

    def merge(self, other: "Faculty") -> None:
        """Fill-missing-don't-clobber merge of another record for the same person.
        Scalar fields only filled if currently empty; research_links + sources unioned.
        Prefer the longer display name (usually the fuller form)."""
        if len(other.name) > len(self.name):
            self.name = other.name
        for f in ("scale", "position", "email", "photo", "cabin"):
            if not getattr(self, f) and getattr(other, f):
                setattr(self, f, getattr(other, f))
        for link in other.research_links:
            if link and link not in self.research_links:
                self.research_links.append(link)
        for src in other.sources:
            if src and src not in self.sources:
                self.sources.append(src)

    def drop_source(self, doc_id: str) -> None:
        """Remove provenance contributed by a document (used on re-ingest)."""
        self.sources = [s for s in self.sources if s.get("doc_id") != doc_id]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
