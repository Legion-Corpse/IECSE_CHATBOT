"""Document ingestion.

A single ingest() pass makes a document both:
  - returnable: registered in the catalog + a card vector for semantic lookup.
  - answerable: text (and image captions) chunked, embedded, stored for retrieval.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from .. import catalog, config
from ..models import Chunk, Document
from ..store import get_store
from .captioner import caption_image
from .chunker import chunk_pages
from .embedder import embed_text, embed_texts
from .loaders import extract_images, extract_tables, load_file


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s or "doc"


def ingest(
    file_path: str | Path,
    *,
    title: str | None = None,
    description: str = "",
    keywords: list[str] | None = None,
    category: str = "",
    drive_link: str = "",
    doc_id: str | None = None,
    copy_file: bool = True,
) -> str:
    """Add a document. Returns its doc_id. Re-ingesting same doc_id replaces it."""
    src = Path(file_path)
    if not src.exists():
        raise FileNotFoundError(src)

    title = title or src.stem.replace("_", " ").title()
    doc_id = doc_id or _slug(title)
    keywords = keywords or []
    store = get_store()
    store.delete_doc(doc_id)  # idempotent re-ingest

    filename = src.name
    if copy_file:
        dest = config.DOCS_DIR / f"{doc_id}{src.suffix.lower()}"
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        filename = dest.name

    pages = load_file(src)
    chunk_pairs = chunk_pages(pages)
    chunks = [
        Chunk(
            id=f"{doc_id}::p{page}::{i}",
            doc_id=doc_id,
            content=text,
            page=page,
            metadata={"title": title},
        )
        for i, (text, page) in enumerate(chunk_pairs)
    ]

    if config.MULTIMODAL and src.suffix.lower() == ".pdf":
        img_dir = config.IMAGES_DIR / doc_id
        for j, (img_path, page) in enumerate(
            extract_images(src, img_dir, min_bytes=config.MIN_IMAGE_BYTES)
        ):
            caption = caption_image(img_path, context=f"{title} page {page}")
            chunks.append(
                Chunk(
                    id=f"{doc_id}::img::p{page}::{j}",
                    doc_id=doc_id,
                    content=caption,
                    modality="image",
                    page=page,
                    image_url=str(img_path),
                    metadata={"title": title},
                )
            )

    table_pairs: list[tuple[str, int]] = []
    if config.INGEST_TABLES and src.suffix.lower() == ".pdf":
        table_pairs = extract_tables(src, config.TABLE_MIN_ROWS)
        for k, (tbl_md, page) in enumerate(table_pairs):
            chunks.append(
                Chunk(
                    id=f"{doc_id}::tbl::p{page}::{k}",
                    doc_id=doc_id,
                    content=tbl_md,
                    modality="table",
                    page=page,
                    metadata={"title": title},
                )
            )

    # faculty extraction: analyze once at ingest -> structured store (not per-query).
    # PDF tables come from table_pairs; docx/csv/xlsx tables are markdown inside pages.
    if config.EXTRACT_FACULTY:
        from ..faculty import extract as extract_faculty
        from ..faculty import get_faculty_store

        fstore = get_faculty_store()
        fstore.drop_doc(doc_id)  # idempotent re-ingest: clear this doc's prior records
        for rec in extract_faculty(doc_id, pages, table_pairs):
            fstore.upsert(rec)

    if chunks:
        embs = embed_texts([c.content for c in chunks])
        store.add(
            config.CHUNKS_COLLECTION,
            ids=[c.id for c in chunks],
            embeddings=embs,
            documents=[c.content for c in chunks],
            metadatas=[c.flat_meta() for c in chunks],
        )

    doc = Document(
        id=doc_id,
        title=title,
        description=description,
        keywords=keywords,
        category=category,
        filename=filename,
        drive_link=drive_link,
        n_chunks=len(chunks),
    )
    catalog.upsert(doc)
    store.add(
        config.CARDS_COLLECTION,
        ids=[doc_id],
        embeddings=[embed_text(doc.card_text())],
        documents=[doc.card_text()],
        metadatas=[{"doc_id": doc_id, "title": title, "category": category}],
    )

    # content changed -> invalidate the answer cache and the in-memory BM25 index
    from ..retrieve import bm25, cache

    cache.clear()
    bm25.invalidate()

    return doc_id


def ingest_directory(
    directory: str | Path,
    *,
    pattern: str | None = None,
    category: str = "",
    keywords: list[str] | None = None,
) -> list[str]:
    """Bulk-ingest matching files in a directory. Title derived from filename. Returns doc_ids.
    Default (pattern=None) ingests every supported type (config.INGEST_EXTS); pass an
    explicit glob to narrow."""
    d = Path(directory)
    if pattern is None:
        files = sorted({f for ext in config.INGEST_EXTS for f in d.glob(f"**/*{ext}")})
    else:
        files = sorted(d.glob(pattern))
    print(f"Found {len(files)} file(s) in {d}")
    doc_ids: list[str] = []
    for f in files:
        try:
            did = ingest(f, category=category, keywords=keywords or [])
            doc_ids.append(did)
            print(f"  ingested {f.name} -> {did}")
        except Exception as e:
            print(f"  ERROR {f.name}: {e}")
    return doc_ids
