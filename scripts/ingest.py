"""Ingest documents into the RAG index.

    python scripts/ingest.py <path> [<path> ...]

Each path is a file or a directory. Directories are scanned for every supported
type (config.INGEST_EXTS). Metadata comes from, in order of precedence:

  1. CLI flags (--title, --keywords, ...) — single file only.
  2. A manifest: --manifest meta.json, or a manifest.json inside the directory.
     JSON array; each entry mirrors ingest() kwargs, plus "file" naming the
     source file relative to the directory. An entry WITHOUT "file" registers a
     link-only returnable document (e.g. a Drive-hosted form with no local copy).
  3. Derived defaults (title from filename).

Examples:
    python scripts/ingest.py samples/                          # rebuild dev index
    python scripts/ingest.py notices/circular_2026.pdf --title "Holiday Circular" --category Notices
    python scripts/ingest.py dept_docs/ --manifest dept_docs/manifest.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import catalog, config, ingest
from rag.ingest.embedder import embed_text
from rag.models import Document
from rag.store import get_store

META_KEYS = {"doc_id", "title", "description", "keywords", "category", "drive_link"}


def load_manifest(path: Path) -> list[dict]:
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError(f"{path}: manifest must be a JSON array of entries")
    for e in entries:
        unknown = set(e) - META_KEYS - {"file"}
        if unknown:
            print(f"  WARN {path.name}: ignoring unknown keys {sorted(unknown)} "
                  f"in entry {e.get('doc_id') or e.get('file')}")
    return entries


def register_link_only(meta: dict) -> str:
    """Register a returnable document that has no local file (external link only)."""
    doc = Document(
        id=meta["doc_id"],
        title=meta.get("title", meta["doc_id"]),
        description=meta.get("description", ""),
        keywords=meta.get("keywords", []),
        category=meta.get("category", ""),
        drive_link=meta.get("drive_link", ""),
    )
    catalog.upsert(doc)
    get_store().add(
        config.CARDS_COLLECTION,
        ids=[doc.id],
        embeddings=[embed_text(doc.card_text())],
        documents=[doc.card_text()],
        metadatas=[{"doc_id": doc.id, "title": doc.title, "category": doc.category}],
    )
    return doc.id


def ingest_one(file: Path, meta: dict) -> str:
    kwargs = {k: meta[k] for k in META_KEYS & meta.keys()}
    return ingest(file, **kwargs)


def collect(paths: list[Path], pattern: str | None) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            if pattern:
                files += sorted(p.glob(pattern))
            else:
                files += sorted({f for ext in config.INGEST_EXTS for f in p.glob(f"**/*{ext}")})
        else:
            files.append(p)
    return files


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Ingest documents into the RAG index.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("paths", nargs="+", type=Path, help="file(s) or directory(ies) to ingest")
    ap.add_argument("--manifest", type=Path, help="JSON manifest with per-file metadata")
    ap.add_argument("--pattern", help='directory glob, e.g. "**/*.pdf" (default: all supported types)')
    ap.add_argument("--title")
    ap.add_argument("--description", default="")
    ap.add_argument("--keywords", help="comma-separated")
    ap.add_argument("--category", default="")
    ap.add_argument("--doc-id", dest="doc_id")
    ap.add_argument("--drive-link", dest="drive_link", default="")
    args = ap.parse_args()

    for p in args.paths:
        if not p.exists():
            ap.error(f"path not found: {p}")

    flags = {
        "title": args.title, "description": args.description,
        "keywords": [k.strip() for k in args.keywords.split(",")] if args.keywords else None,
        "category": args.category, "doc_id": args.doc_id, "drive_link": args.drive_link,
    }
    flags = {k: v for k, v in flags.items() if v}

    files = collect(args.paths, args.pattern)
    if flags and (len(files) != 1 or any(p.is_dir() for p in args.paths)):
        ap.error("metadata flags (--title etc.) require exactly one file path; "
                 "use a manifest for directories")

    # manifest: explicit flag, else manifest.json in any given directory
    by_file: dict[str, dict] = {}
    link_only: list[dict] = []
    manifests = [args.manifest] if args.manifest else \
        [p / "manifest.json" for p in args.paths if p.is_dir() and (p / "manifest.json").exists()]
    for mpath in manifests:
        for e in load_manifest(mpath):
            if e.get("file"):
                by_file[e["file"]] = e
            elif e.get("doc_id"):
                link_only.append(e)
            else:
                print(f"  WARN {mpath.name}: entry needs 'file' or 'doc_id', skipped: {e}")

    ok: list[str] = []
    failed: list[tuple[str, str]] = []

    for f in files:
        meta = flags or by_file.get(f.name, {})
        try:
            did = ingest_one(f, meta)
            ok.append(did)
            n = (catalog.get(did) or Document(id=did, title="")).n_chunks
            print(f"  ingested {f.name} -> {did} ({n} chunks)")
        except Exception as e:
            failed.append((f.name, str(e)))
            print(f"  ERROR {f.name}: {e}")

    for meta in link_only:
        try:
            did = register_link_only(meta)
            ok.append(did)
            print(f"  registered link-only doc -> {did}")
        except Exception as e:
            failed.append((meta["doc_id"], str(e)))
            print(f"  ERROR {meta['doc_id']}: {e}")

    print(f"\ndone: {len(ok)} ingested, {len(failed)} failed")
    print(f"  chunks: {get_store().count(config.CHUNKS_COLLECTION)}")
    print(f"  doc cards: {get_store().count(config.CARDS_COLLECTION)}")
    if failed:
        print("failures:")
        for name, err in failed:
            print(f"  {name}: {err}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
