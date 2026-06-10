# IECSE Chatbot

An AI assistant for the **School of Computer Science & Engineering, MIT Manipal**. Students and faculty ask questions in natural language and get answers grounded in department documents — course info, grading policy, fee structure, faculty directory, forms and notices — with the source cited or the original file returned.

This repository contains the **RAG (retrieval-augmented generation) system**: ingestion, retrieval, and answer generation, exposed as a small Python library. Backend API, web frontend, authentication, and deployment are separate components that consume this library.

## What it does

- **Document retrieval** — "send me the attendance condonation form" returns the actual file or a link, no LLM call needed.
- **Faculty lookup** — "what is Dr Anita Rao's email?" or "who is the HOD?" answers from a structured faculty store built once at ingest, not re-derived per query.
- **Question answering** — general questions are answered from department documents with cited sources (file + page).
- **Conversational follow-ups** — "what is *her* email?" after discussing a professor resolves the reference and routes correctly.
- **Multimodal & structured documents** — PDF figures are captioned and retrievable; tables (fee structures, course lists, timetables) are extracted and indexed as structured data, not lossy text.
- **Hybrid retrieval** — dense vector search (semantic) combined with BM25 (exact terms — course codes, names) via reciprocal rank fusion.
- **Graceful degradation** — if no LLM provider is reachable, the system still returns the most relevant passages instead of failing.

## Architecture

```mermaid
flowchart TD
    Q[User query] --> I[Intent classifier]
    I -->|Document request| D[Semantic doc-card search]
    D -->|Found| F[Return file / link]
    D -->|Ambiguous| O[Return options]
    D -->|Miss| R[Question answering]
    I -->|Faculty lookup| L[Structured faculty store]
    L -->|Found / ambiguous| A[Return faculty answer]
    L -->|Miss| R
    I -->|Question| R
    R --> C[Semantic answer cache]
    C -->|Hit| H[Cached answer]
    C -->|Miss| V[Hybrid retrieval: dense + BM25]
    V --> E[Optional reranker]
    E --> G[LLM provider chain]
    G --> X[Extractive fallback]
```

Documents are ingested once: each file becomes both a **returnable** record (catalog entry + searchable card for "give me the X form" requests) and **answerable** content (chunked, embedded, and indexed for QA). Faculty facts, tables, and image captions are extracted at ingest time into structured stores so query-time lookups are exact and cheap.

## Tech stack

| Layer | Choice |
| --- | --- |
| Embeddings | MiniLM (384-dim), local ONNX runtime — no GPU, no torch |
| Vector store | Chroma (local) / pgvector on Postgres (production) |
| Sparse retrieval | BM25 (Okapi, pure Python) fused with dense via RRF |
| Generation | Free-tier provider chain — Gemini → Groq → Ollama → extractive fallback |
| Document parsing | PDF (pypdf, pdfplumber, PyMuPDF), DOCX, CSV, XLSX |
| Faculty/structured extraction | Deterministic table parsing + gated LLM extraction |

The system runs entirely on free-tier and open-source components. Embedding and chunking are torch-free by default; the only opt-in heavy dependency is an optional cross-encoder reranker.

## Project layout

```
rag/                  # the RAG library
  ingest/             # loaders (PDF/DOCX/CSV/XLSX), chunking, embeddings, captioning
  store/              # vector store interface (Chroma dev, pgvector production)
  retrieve/           # intent routing, hybrid search, rerank, generation, caching
  faculty/            # structured faculty store, extraction, lookup
  memory/             # conversation history and rolling summaries
  eval/               # evaluation fixtures and harness
scripts/              # ingest.py (ingest any files/folder), chat.py (CLI demo)
samples/              # sample department documents used for local testing
rag_data/             # generated index and stores (not checked in)
```

## Getting started

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
python -m pip install -r requirements.txt

python scripts/ingest.py samples/   # ingest the sample documents
python scripts/chat.py              # interactive CLI chat
```

To index your own documents, point the ingest script at any file or folder (PDF, DOCX, CSV, XLSX, TXT/MD). An optional `manifest.json` in the folder supplies per-file titles, keywords, and links:

```bash
python scripts/ingest.py path\to\dept_docs
```

See `rag/README.md` for the library's public API, configuration, and integration details.

## Configuration

All behavior is controlled via environment variables loaded from a `.env` file (see `.env.example`). Nothing is hardcoded — embedding backend, retrieval thresholds, ingestion toggles, and the generation provider chain are all configurable. API keys are never stored in source.

## Scope

This repository owns ingestion, retrieval, and answer generation as a standalone Python library. It does not include a web API, frontend, user accounts, or hosting — those are built separately and consume this library through its public functions (`ingest`, `answer`, `get_document_file`).
