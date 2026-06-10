"""Local text embeddings (all-MiniLM-L6-v2, 384-dim). Free, no API.

Two backends, chosen by `config.EMBED_BACKEND` (env `RAG_EMBED_BACKEND`):
  1. "onnx" (default) — chromadb's bundled ONNX MiniLM. onnxruntime, no torch.
  2. "st" — sentence-transformers. Same MiniLM weights but pulls torch (~2GB).
Switching backend changes vectors slightly -> reindex (scripts/ingest.py).
"""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from importlib import import_module

from .. import config

logger = logging.getLogger("rag")


def _onnx_encoder():
    # import from the submodule directly: the `embedding_functions` package
    # __init__ eagerly imports a sentence-transformers wrapper, which pulls torch
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

    ef = ONNXMiniLM_L6_V2()

    def _encode(texts):
        vecs = ef(texts)
        out = []
        for v in vecs:  # normalize for cosine; cast to plain float
            n = math.sqrt(sum(float(x) * float(x) for x in v)) or 1.0
            out.append([float(x) / n for x in v])
        return out

    return _encode


def _st_encoder():
    SentenceTransformer = import_module("sentence_transformers").SentenceTransformer
    model = SentenceTransformer(config.TEXT_EMBED_MODEL)

    def _encode(texts):
        return model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).tolist()

    return _encode


@lru_cache(maxsize=1)
def _backend():
    # default: ONNX (no torch). "st" opts into sentence-transformers.
    if config.EMBED_BACKEND == "st":
        try:
            return _st_encoder()
        except Exception:
            logger.debug(
                "sentence-transformers backend unavailable; using ONNX", exc_info=True
            )
    return _onnx_encoder()


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    return _backend()(list(texts))


def embed_text(text: str) -> list[float]:
    return embed_texts([text])[0]
