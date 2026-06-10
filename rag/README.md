# RAG system

Standalone RAG library for the School of Computer Science & Engineering chatbot at MIT Manipal. The backend imports the library; this repo does not include a web API, frontend, auth, or deployment code.

## Public API

```python
from rag import answer, answer_stream, get_document_file, ingest, ingest_directory

doc_id = ingest(
    "forms/bonafide.pdf",
    title="Bonafide Certificate Form",
    description="Bonafide application form for students.",
    keywords=["bonafide", "certificate", "form"],
    category="Forms",
    drive_link="https://...",
)

answer("give me the bonafide form")       # document mode: returns file/link metadata
answer("what is Dr Anita Rao's email?")   # faculty mode: structured faculty lookup
answer("what is the attendance rule?")    # question mode: RAG answer + named sources
```

`answer()` returns a dictionary with common keys:

```text
mode, answer, citations, doc_ids, from_cache, provider, images
```

Document mode also includes `document` and `options`; faculty mode includes `faculty` and `options`.

## Routing behavior

- **Document request**: explicit file requests such as “send the attendance form” use semantic document-card lookup and return the actual file path, served URL, or external Drive link. No LLM call is needed.
- **Faculty lookup**: queries for faculty email, cabin, designation, or research are answered from the structured faculty store built during ingest. Role queries ("who is the HOD?") resolve by position match. Misses fall back to normal RAG.
- **Question answering**: the library retrieves chunks with dense MiniLM search plus true BM25 sparse recall (RRF-fused), optionally reranks, then generates through the configured provider chain. Answers cite source names/pages and only return files when explicitly requested.
- **Conversational follow-ups**: when `history` is passed, short follow-up queries are condensed into standalone questions (pronouns resolved) before routing and retrieval, so "what is her email?" works after discussing a professor.

## Setup

From the repository root:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt

python scripts/ingest.py samples/    # ingest the sample documents
python scripts/chat.py
python rag/eval/run_eval.py
```

`scripts/ingest.py` ingests any file or directory of supported types. A `manifest.json` in the directory (or `--manifest`) supplies per-file metadata — title, description, keywords, category, doc_id, drive_link — and entries without a `file` register link-only documents (e.g. Drive-hosted forms). Single files can pass metadata as flags (`--title`, `--keywords`, ...).

## Environment variables

Keys are loaded from `.env` at the repo root via `python-dotenv`. `.env` is gitignored and should be the only place for secrets.

```text
GEMINI_API_KEY=              # optional; enables Gemini generation and vision
GROQ_API_KEY=                # optional fallback provider
RAG_LLM_ORDER=gemini,groq,ollama
RAG_STORE_BACKEND=chroma     # chroma or pgvector
DATABASE_URL=                # required for pgvector
RAG_EMBED_BACKEND=onnx       # default no-torch MiniLM backend; st is opt-in
RAG_USE_RERANK=0             # set 1 for bge cross-encoder reranking; pulls torch
RAG_MULTIMODAL=1             # extract/caption/index PDF images
RAG_INGEST_TABLES=1          # extract/index PDF tables
RAG_EXTRACT_FACULTY=1        # build structured faculty records at ingest
RAG_DEBUG=0                  # set 1 for provider/vision/extraction debug logs
RAG_USE_BM25=1               # true sparse recall (stdlib BM25 over whole corpus, RRF-fused)
RAG_CONDENSE=1               # rewrite conversational follow-ups into standalone queries
```

If no generation provider is configured, the router returns an extractive answer from the retrieved passages instead of failing.

## Ingestion

`ingest()` makes every document both:

- **Returnable**: registered in `documents.json` and embedded as a document card for semantic file lookup.
- **Answerable**: loaded, chunked, embedded, and stored in the vector backend.

Supported source types are PDF, TXT/MD, DOCX, CSV, and XLSX. PDF ingestion can also extract embedded images with PyMuPDF and real text tables with pdfplumber. DOCX/CSV/XLSX tables are normalized to markdown before indexing.

Faculty facts are extracted once during ingest using deterministic table header matching plus a gated LLM prose pass. Re-ingesting the same `doc_id` deletes prior vectors/faculty provenance for that document before inserting replacements.

Every successful `ingest()` clears the semantic answer cache so content changes do not serve stale answers.

## Storage

- **Vector store**: Chroma by default, or pgvector via `RAG_STORE_BACKEND=pgvector` and `DATABASE_URL`.
- **Catalog**: JSON dev store at `rag_data/documents.json`.
- **Faculty**: JSON dev store at `rag_data/faculty.json` behind `FacultyStore`.
- **Memory**: JSON dev store at `rag_data/memory.json` behind `MemoryStore`.
- **Answer cache**: JSON dev store at `rag_data/answer_cache.json`.

Only the vector store currently has a production backend. The JSON stores are suitable for local development, not high-concurrency deployment.

## Package layout

- `ingest/` — loaders, table/image extraction, chunking, embeddings, captioning, ingestion pipeline.
- `store/` — `VectorStore` interface, Chroma dev store, pgvector adapter.
- `retrieve/` — intent routing, document finder, hybrid retrieval, optional rerank, provider router, answer cache, public answer orchestration.
- `faculty/` — faculty store interface, JSON dev store, extraction, fuzzy lookup.
- `memory/` — memory store interface, JSON dev store, rolling summaries.
- `eval/` — question and conversation fixtures plus the local evaluation harness.

## Testing

After changes to `rag/`, rebuild the sample index and run the eval harness:

```bash
python scripts/ingest.py samples/
python rag/eval/run_eval.py
```

The harness checks document-return accuracy, QA retrieval, faculty lookups (including role-based queries), table and multimodal citation, graceful refusal on out-of-scope questions, and memory/follow-up resolution.
