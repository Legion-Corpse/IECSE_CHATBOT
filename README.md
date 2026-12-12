# IECSE Chatbot

A retrieval-augmented generation (RAG) library that answers questions about the documents of a university computer science department, written in Python.

I built it for the School of Computer Science and Engineering at MIT Manipal, where students and faculty ask the same things again and again: where a form is, what the grading scale says, who the head of department is, what a course code is worth. The answers sit in PDFs, Word files and spreadsheets, so I wanted an assistant that sends the actual file when someone asks for a form, looks up facts such as an email address exactly instead of generating them, and only calls a language model for open questions. This repository holds only that RAG core (ingestion, retrieval and answer generation). It has no web API, frontend, accounts or hosting, and the documents in `samples/` are sample data for local testing.

## What it does

The library routes each query to one of three paths with a rule-based intent classifier:

- Document request: "send me the attendance condonation form" returns the file or link from a catalogue, without calling an LLM.
- Faculty lookup: "what is Dr Anita Rao's email?" or "who is the HOD?" is answered from a structured faculty store that is built once at ingest. If it finds nothing, the query falls through to question answering.
- Question answering: hybrid retrieval over chunked documents, then generation with source citations (file and page).

It also keeps conversation memory with rolling summaries, so a follow-up such as "what is her email?" is rewritten into a standalone question before routing. A semantic answer cache sits in front of retrieval. Tables in PDFs are extracted at ingest, and PDF images are captioned so they can be retrieved. If no LLM provider is reachable, it returns the most relevant passages, and if retrieval is below the relevance threshold it says it could not find the answer instead of guessing.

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

Each document is ingested once and becomes two things: a returnable record (a catalogue entry plus a searchable card) and answerable content (chunked, embedded and indexed). Faculty facts, tables and image captions are extracted at ingest, so query-time lookups are exact and cheap.

Retrieval combines dense search with a BM25 implementation I wrote in `rag/retrieve/bm25.py`, fused with reciprocal rank fusion (`rag/retrieve/hybrid.py`). Dense search finds paraphrases and BM25 finds exact terms such as course codes.

## Tech stack

Python 3.12, Chroma (or pgvector on Postgres) as the vector store, MiniLM 384-dimension embeddings through ONNX Runtime (no torch in the default install), and pypdf, pdfplumber, PyMuPDF, python-docx and openpyxl for parsing. Generation goes through a provider chain of Gemini (`gemini-2.0-flash`), Groq (`llama-3.3-70b-versatile`) and Ollama (`llama3.2`), followed by the extractive fallback. A cross-encoder reranker is available but off by default, and it needs sentence-transformers and torch.

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

python scripts/ingest.py samples/   # ingest the sample documents
python scripts/chat.py              # interactive CLI chat
```

Copy `.env.example` to `.env` and set `GEMINI_API_KEY` or `GROQ_API_KEY` to get generated answers. Without a key (and without a local Ollama model) the question path returns extractive answers made of the best-matching passages. Document and faculty lookups work without any key. All behaviour, including thresholds, the provider order (`RAG_LLM_ORDER`) and the store backend (`RAG_STORE_BACKEND`), is set through environment variables read in `rag/config.py`.

To index your own files, pass a file or folder (PDF, DOCX, CSV, XLSX, TXT, MD) to the ingest script. An optional `manifest.json` in the folder supplies per-file titles, keywords and links:

```bash
python scripts/ingest.py path/to/dept_docs
```

The public API (`ingest`, `answer`, `answer_stream`, `get_document_file`) is described in [rag/README.md](rag/README.md).

## Project structure

```
rag/
  ingest/     loaders, chunking, embeddings, image captioning
  store/      vector store interface (Chroma, pgvector)
  retrieve/   intent routing, hybrid search, rerank, answer generation, cache
  faculty/    structured faculty store, extraction, lookup
  memory/     conversation history and rolling summaries
  eval/       gold questions, conversations and the eval harness
scripts/      ingest.py and chat.py
samples/      sample department documents for local testing
```

## Evaluation

There is an evaluation harness, and I have not recorded a pass rate in this repository. It reads `rag/eval/questions.yaml`, which holds 16 gold queries covering document requests, retrieval hits, out-of-scope questions that should be refused, faculty lookups, tables and multimodal content, and `rag/eval/conversations.yaml`, which holds follow-up conversations. After ingesting the samples, run it with:

```bash
python rag/eval/run_eval.py
```

It prints PASS or FAIL for each case. The question checks depend on which LLM provider answers, so results can differ between runs and keys.

## Status and limitations

The library works end to end through the CLI, and it has no unit test suite or CI yet. The evaluation harness is the only automated check, and it is run by hand. The faculty and table extractors rely on the layout of the sample documents, so other document formats may need changes to the header settings in `rag/config.py`. PyMuPDF is AGPL-licensed, which matters if the library is reused elsewhere.

## Credits

Written by Abhyuday Gupta.
