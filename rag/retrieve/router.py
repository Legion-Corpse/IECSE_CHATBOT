"""LLM generation with a provider fallback chain and graceful degradation.

Providers are tried in config.LLM_ORDER (default Gemini -> Groq -> Ollama),
each a separate quota. If all are unavailable/throttled, falls back to an
extractive answer built from the retrieved chunks so a response is always returned.
"""

from __future__ import annotations

import logging
from importlib import import_module
from typing import Any

from .. import config

logger = logging.getLogger("rag")

_SYS = (
    "You are the CS&E department assistant for MIT Manipal. Answer ONLY from the "
    "provided context. If the context lacks the answer, say so and suggest asking "
    "the department office. Be concise. Do not invent links or facts."
)


def _prompt(
    query: str,
    chunks: list[dict[str, Any]],
    history: list[dict] | None = None,
    summary: str = "",
) -> str:
    ctx = "\n\n".join(
        f"[{i + 1}] (p.{c['metadata'].get('page', '?')}) {c['document']}"
        for i, c in enumerate(chunks)
    )
    blocks = [_SYS, f"CONTEXT:\n{ctx}"]
    if summary and summary.strip():
        blocks.append(f"CONVERSATION SUMMARY:\n{summary.strip()}")
    if history:
        lines = [
            f"{'User' if m.get('role') == 'user' else 'Assistant'}: {m.get('content', '')}"
            for m in history
        ]
        blocks.append("RECENT MESSAGES:\n" + "\n".join(lines))
    blocks.append(f"QUESTION: {query}\n\nANSWER:")
    return "\n\n".join(blocks)


def _try_gemini(prompt: str, images: list[str] | None = None) -> str | None:
    if not config.GEMINI_API_KEY:
        return None
    # new SDK (google-genai) preferred
    try:
        from google import genai

        client = genai.Client(api_key=config.GEMINI_API_KEY)
        contents: list = [prompt]
        if images:  # multimodal: attach retrieved image bytes for visual reasoning
            from pathlib import Path

            from google.genai import types

            for p in images[:3]:
                try:
                    contents.append(
                        types.Part.from_bytes(
                            data=Path(p).read_bytes(), mime_type="image/png"
                        )
                    )
                except Exception:
                    pass
        resp = client.models.generate_content(
            model=config.GEMINI_MODEL, contents=contents
        )
        if resp.text:
            return resp.text.strip()
    except Exception:
        logger.debug("gemini (new SDK) call failed", exc_info=True)
    # legacy SDK (google-generativeai) fallback
    try:
        genai = import_module("google.generativeai")
        genai.configure(api_key=config.GEMINI_API_KEY)
        model = genai.GenerativeModel(config.GEMINI_MODEL)
        return model.generate_content(prompt).text.strip()
    except Exception:
        logger.debug("gemini (legacy SDK) call failed", exc_info=True)
        return None


def _try_groq(prompt: str) -> str | None:
    if not config.GROQ_API_KEY:
        return None
    try:
        from groq import Groq

        client = Groq(api_key=config.GROQ_API_KEY)
        resp = client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.choices[0].message.content
        return text.strip() if text else None
    except Exception:
        logger.debug("groq call failed", exc_info=True)
        return None


def _try_ollama(prompt: str) -> str | None:
    """Local model via Ollama. Requires `ollama serve` + the model pulled."""
    import json
    import urllib.request

    url = f"{config.OLLAMA_HOST}/api/generate"
    body = json.dumps(
        {"model": config.OLLAMA_MODEL, "prompt": prompt, "stream": False}
    ).encode()
    try:
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
        text = (data.get("response") or "").strip()
        return text or None
    except Exception:
        logger.debug("ollama call failed", exc_info=True)
        return None


_PROVIDERS = {"gemini": _try_gemini, "groq": _try_groq, "ollama": _try_ollama}


def _extractive(chunks: list[dict[str, Any]]) -> str:
    """Degraded mode: return top chunks verbatim when no LLM is available."""
    parts = [c["document"].strip() for c in chunks[:3]]
    return (
        "(Generated answer unavailable right now — showing the most relevant "
        "passages.)\n\n" + "\n\n---\n\n".join(parts)
    )


def complete(prompt: str) -> str | None:
    """Raw completion through the provider chain (no RAG context/extractive floor).
    Used for utility calls like summarization. Returns text or None if all fail."""
    for name in config.LLM_ORDER:
        fn = _PROVIDERS.get(name)
        if not fn:
            continue
        out = fn(prompt)
        if out:
            return out
    return None


def generate(
    query: str,
    chunks: list[dict[str, Any]],
    history: list[dict] | None = None,
    summary: str = "",
    images: list[str] | None = None,
) -> dict[str, Any]:
    """Try providers in config.LLM_ORDER; extractive is the final floor.
    Returns {text, provider}. provider='extractive' means degraded mode.
    images: paths sent to Gemini for visual reasoning when retrieved chunks are images."""
    prompt = _prompt(query, chunks, history, summary)
    for name in config.LLM_ORDER:
        fn = _PROVIDERS.get(name)
        if not fn:
            continue
        out = _try_gemini(prompt, images=images) if name == "gemini" else fn(prompt)
        if out:
            return {"text": out, "provider": name}
    return {"text": _extractive(chunks), "provider": "extractive"}
