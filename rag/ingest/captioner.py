"""Caption extracted images with a vision model at ingest time.

The caption is embedded as a text chunk, so images are retrievable through the
text pipeline. Tries Gemini vision then Groq vision, caches by image hash, and
falls back to a context placeholder when no vision model is available.
"""
from __future__ import annotations
import base64
import hashlib
import json
import logging
import os
from pathlib import Path

from .. import config

logger = logging.getLogger("rag")

_PROMPT = (
    "Describe this image from a university department document in 1-2 sentences. "
    "If it is a table or chart, state what data it shows. Be specific and factual."
)


def _cache() -> dict:
    if config.CAPTION_CACHE_PATH.exists():
        try:
            return json.loads(config.CAPTION_CACHE_PATH.read_text(encoding="utf-8") or "{}")
        except (json.JSONDecodeError, OSError):
            return {}   # empty/corrupt -> rebuild captions
    return {}


def _save_cache(c: dict) -> None:
    from ..utils import atomic_write_json
    atomic_write_json(config.CAPTION_CACHE_PATH, c, indent=None)


def _gemini_vision(img: bytes) -> str | None:
    if not config.GEMINI_API_KEY:
        return None
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=config.GEMINI_API_KEY)
        resp = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=[types.Part.from_bytes(data=img, mime_type="image/png"), _PROMPT],
        )
        return (resp.text or "").strip() or None
    except Exception:
        logger.debug("gemini vision caption failed", exc_info=True)
        return None


def _groq_vision(img: bytes) -> str | None:
    if not config.GROQ_API_KEY:
        return None
    try:
        from groq import Groq
        client = Groq(api_key=config.GROQ_API_KEY)
        b64 = base64.b64encode(img).decode()
        model = os.getenv("RAG_GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": _PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]}],
        )
        return resp.choices[0].message.content.strip() or None
    except Exception:
        logger.debug("groq vision caption failed", exc_info=True)
        return None


def caption_image(image_path: str | Path, context: str = "") -> str:
    """Return a caption for the image. context = '{doc title} page {n}' for the
    placeholder fallback. Cached by file content hash."""
    data = Path(image_path).read_bytes()
    h = hashlib.md5(data).hexdigest()
    cache = _cache()
    if h in cache:
        return cache[h]

    caption = _gemini_vision(data) or _groq_vision(data)
    if not caption:
        caption = f"Figure/image in {context}".strip() or "Document image"

    cache[h] = caption
    _save_cache(cache)
    return caption
