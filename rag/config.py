"""Central config. Tweak here, not scattered across modules."""

import logging
import os
from pathlib import Path

# --- diagnostics ---
DEBUG = os.getenv("RAG_DEBUG", "0") == "1"  # surface otherwise-swallowed errors
logging.getLogger("rag").setLevel(logging.DEBUG if DEBUG else logging.WARNING)

# --- paths ---
BASE_DIR = Path(os.getenv("RAG_BASE_DIR", Path(__file__).resolve().parent.parent))

# load .env from repo root (keys, DB url). Safe no-op if python-dotenv missing.
try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except Exception:
    pass

DATA_DIR = Path(os.getenv("RAG_DATA_DIR", BASE_DIR / "rag_data"))
DOCS_DIR = DATA_DIR / "docs"  # stored source PDFs (returnable files)
IMAGES_DIR = DATA_DIR / "docs" / "images"  # extracted images from PDFs (multimodal)
STORE_DIR = DATA_DIR / "vector_store"  # Chroma persistence
CATALOG_PATH = DATA_DIR / "documents.json"  # document registry (returnable docs)
CACHE_PATH = DATA_DIR / "answer_cache.json"
MEMORY_PATH = (
    DATA_DIR / "memory.json"
)  # dev conversation memory (backend swaps for Mongo/PG)

for _d in (DATA_DIR, DOCS_DIR, IMAGES_DIR, STORE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- models ---
TEXT_EMBED_MODEL = os.getenv(
    "RAG_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
TEXT_EMBED_DIM = 384  # MiniLM dim; changing requires a full reindex
# embedding backend: "onnx" (chromadb bundled MiniLM, onnxruntime, NO torch — default)
# or "st" (sentence-transformers; higher quality but pulls torch ~2GB). Same weights.
EMBED_BACKEND = os.getenv("RAG_EMBED_BACKEND", "onnx").lower()
RERANK_MODEL = os.getenv("RAG_RERANK_MODEL", "BAAI/bge-reranker-base")
USE_RERANK = os.getenv("RAG_USE_RERANK", "0") == "1"  # cross-encoder; heavy, opt-in

# --- storage backend ---
STORE_BACKEND = os.getenv(
    "RAG_STORE_BACKEND", "chroma"
)  # "chroma" (dev) | "pgvector" (prod)
STORE_BATCH_SIZE = int(
    os.getenv("RAG_STORE_BATCH_SIZE", "1000")
)  # batch inserts (big PDFs -> 1000s of chunks)
DATABASE_URL = os.getenv("DATABASE_URL", "")  # postgres conn string for pgvector
PG_TABLE = os.getenv("RAG_PG_TABLE", "rag_vectors")

# --- collections ---
CHUNKS_COLLECTION = "chunks"  # answerable: PDF text chunks
CARDS_COLLECTION = "doc_cards"  # returnable: one card per document for doc lookup

# --- chunking ---
CHUNK_SIZE = 320  # smaller chunks keep a single fact from being diluted
CHUNK_OVERLAP = 64

# --- structured / tables ---
INGEST_TABLES = (
    os.getenv("RAG_INGEST_TABLES", "1") == "1"
)  # extract real text tables from PDFs
TABLE_MIN_ROWS = int(os.getenv("RAG_TABLE_MIN_ROWS", "2"))  # skip 1-row noise
# supported source extensions: dispatch (load_file) + bulk glob (ingest_directory)
INGEST_EXTS = tuple(
    e if e.startswith(".") else "." + e
    for e in os.getenv("RAG_INGEST_EXTS", ".pdf,.txt,.md,.docx,.csv,.xlsx").split(",")
    if e.strip()
)

# --- multimodal ---
MULTIMODAL = (
    os.getenv("RAG_MULTIMODAL", "1") == "1"
)  # extract + caption + index PDF images
USE_CLIP = os.getenv("RAG_USE_CLIP", "0") == "1"  # image-vector search; needs torch
MIN_IMAGE_BYTES = int(os.getenv("RAG_MIN_IMAGE_BYTES", "3000"))  # skip tiny logos/icons
CAPTION_CACHE_PATH = DATA_DIR / "caption_cache.json"  # image-hash -> caption

# --- memory ---
MEMORY_WINDOW = int(
    os.getenv("RAG_MEMORY_WINDOW", "4")
)  # recent raw turns kept in prompt

# --- faculty extraction (structured store built at ingest, not per-query) ---
EXTRACT_FACULTY = (
    os.getenv("RAG_EXTRACT_FACULTY", "1") == "1"
)  # extract faculty records on ingest
FACULTY_PATH = DATA_DIR / "faculty.json"  # dev store; backend swaps to PG
FACULTY_MIN_EMAILS = int(
    os.getenv("RAG_FACULTY_MIN_EMAILS", "2")
)  # doc looks faculty-ish -> run LLM prose pass
FACULTY_FUZZY_MIN = float(
    os.getenv("RAG_FACULTY_FUZZY_MIN", "0.62")
)  # name match threshold (difflib ratio)
FACULTY_AMBIG_MARGIN = float(
    os.getenv("RAG_FACULTY_AMBIG_MARGIN", "0.08")
)  # 2nd within this -> disambiguate


def _aliases(env: str, default: str) -> tuple[str, ...]:
    return tuple(
        a.strip().lower() for a in os.getenv(env, default).split(",") if a.strip()
    )


# column-header aliases for the deterministic table pass (env-overridable, no inline strings)
FACULTY_NAME_HEADERS = _aliases(
    "RAG_FACULTY_NAME_HEADERS", "name,faculty,faculty name,full name"
)
FACULTY_EMAIL_HEADERS = _aliases(
    "RAG_FACULTY_EMAIL_HEADERS", "email,e-mail,mail,email id,email address"
)
FACULTY_POSITION_HEADERS = _aliases(
    "RAG_FACULTY_POSITION_HEADERS", "position,designation,role,title,scale"
)
FACULTY_CABIN_HEADERS = _aliases(
    "RAG_FACULTY_CABIN_HEADERS", "cabin,room,office,cabin no,room no,location"
)
FACULTY_RESEARCH_HEADERS = _aliases(
    "RAG_FACULTY_RESEARCH_HEADERS", "research,research links,profile,scholar,interests"
)
# role words: queries like "who is the HOD?" resolve by position match, no name needed
FACULTY_ROLE_WORDS = _aliases(
    "RAG_FACULTY_ROLE_WORDS", "hod,head of department,head of the department"
)

# --- retrieval ---
QA_TOP_K = 8  # chunks fed to generation after rerank
QA_FETCH_K = 30  # candidates before rerank
QA_MIN_SIM = 0.20  # cosine; below = "not enough info"
DOC_TOP_K = 3  # doc cards considered for a document request
DOC_MIN_SIM = 0.35  # below = no confident document match
DOC_AMBIG_MARGIN = 0.07  # if 2nd card within this of 1st -> disambiguate
CACHE_SIM = 0.95  # semantic cache hit threshold
USE_BM25 = os.getenv("RAG_USE_BM25", "1") == "1"  # true sparse recall (stdlib BM25)
BM25_ONLY_SIM = float(
    os.getenv("RAG_BM25_ONLY_SIM", "0.25")
)  # BM25-only hit score: above QA_MIN_SIM, below confident dense

# --- conversational retrieval ---
CONDENSE = (
    os.getenv("RAG_CONDENSE", "1") == "1"
)  # rewrite follow-ups into standalone queries
CONDENSE_MAX_WORDS = int(
    os.getenv("RAG_CONDENSE_MAX_WORDS", "12")
)  # longer queries assumed self-contained

# --- generation (free LLM, fallback chain) ---
# Set any of these env vars to enable live generation; else extractive fallback.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("RAG_GEMINI_MODEL", "gemini-2.0-flash")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("RAG_GROQ_MODEL", "llama-3.3-70b-versatile")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("RAG_OLLAMA_MODEL", "llama3.2")


LLM_ORDER = [
    p.strip()
    for p in os.getenv("RAG_LLM_ORDER", "gemini,groq,ollama").split(",")
    if p.strip()
]
