"""Rolling conversation summary.

Keeps prompt size bounded as a conversation grows. First turn summarizes from
scratch; later turns fold the new exchange into the existing summary. Degrades to
a cheap append when no LLM is available.
"""
from __future__ import annotations

from .base import MemoryStore
from ..retrieve import router

_FIRST = (
    "You are a conversation summarizer.\n"
    "A new conversation just started. Write a 2-3 sentence summary capturing "
    "the topic, what the user asked, and the key answer.\n\n"
    "User: {u}\nAssistant: {a}\n\nSummary:"
)
_FOLD = (
    "You are a conversation summarizer.\n"
    "Update the summary by folding in the latest exchange.\n"
    "Rules: keep under 6 sentences; preserve important old context; "
    "add only meaningful new info; drop filler.\n\n"
    "EXISTING SUMMARY:\n{s}\n\nNEW EXCHANGE:\nUser: {u}\nAssistant: {a}\n\nUpdated Summary:"
)


def update_rolling_summary(conv_id: str, user_msg: str, reply: str,
                           store: MemoryStore) -> str:
    existing = store.get_summary(conv_id).strip()
    prompt = (_FOLD.format(s=existing, u=user_msg, a=reply) if existing
              else _FIRST.format(u=user_msg, a=reply))
    new = router.complete(prompt)
    if not new:  # no LLM available -> degrade so memory still advances
        new = (existing + f" | User asked: {user_msg[:60]}").strip(" |")
    new = new.strip()
    store.set_summary(conv_id, new)
    return new
