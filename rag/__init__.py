"""IECSE Chatbot — RAG system (standalone library).

Public API (everything the backend needs):
    ingest(file_path, ...)      -> doc_id   # add a document: returnable + answerable
    ingest_directory(dir, ...)  -> [doc_id] # bulk ingest
    answer(query, ...)          -> dict     # route to doc-return / faculty / QA
    answer_stream(query, ...)   -> Iterator # streaming variant
    get_document_file(doc_id)   -> path     # resolve stored file for download

Everything else is internal.
"""
from .ingest.pipeline import ingest, ingest_directory
from .retrieve.answer import answer, answer_stream


def get_document_file(doc_id: str) -> str | None:
    """Absolute path to the stored PDF for a doc_id, or None if not on disk.
    Backend uses this to stream/download the actual file to the user."""
    from . import catalog, config
    doc = catalog.get(doc_id)
    if not doc or not doc.filename:
        return None
    path = config.DOCS_DIR / doc.filename
    return str(path) if path.exists() else None


__all__ = ["ingest", "ingest_directory", "answer", "answer_stream", "get_document_file"]
