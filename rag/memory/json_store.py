"""JSON-file MemoryStore — dev/demo only. Backend replaces with Mongo/Postgres.

Conversation doc shape (mirrors prod intent + DATABASE DESIGN.txt):
  { conversation_id, user_id, title, created_at, summary, messages: [{role, content, ts}] }
"""
from __future__ import annotations
import json
import uuid
from datetime import datetime, timezone
from typing import Any

from .base import MemoryStore
from .. import config


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JsonMemoryStore(MemoryStore):
    def __init__(self, path=None):
        self.path = path or config.MEMORY_PATH
        self._db: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                self._db = json.loads(self.path.read_text(encoding="utf-8") or "{}")
            except (json.JSONDecodeError, OSError):
                self._db = {}   # empty/corrupt (e.g. killed mid-write) -> start fresh

    def _save(self) -> None:
        from ..utils import atomic_write_json
        atomic_write_json(self.path, self._db)

    def create_conversation(self, user_id: str, title: str) -> str:
        conv_id = uuid.uuid4().hex[:12]
        self._db[conv_id] = {
            "conversation_id": conv_id, "user_id": user_id, "title": title,
            "created_at": _now(), "summary": "", "messages": [],
        }
        self._save()
        return conv_id

    def _conv(self, conv_id: str) -> dict:
        if conv_id not in self._db:
            raise ValueError(f"conversation '{conv_id}' not found")
        return self._db[conv_id]

    def add_message(self, conv_id: str, role: str, content: str) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError("role must be 'user' or 'assistant'")
        self._conv(conv_id)["messages"].append({"role": role, "content": content, "ts": _now()})
        self._save()

    def get_recent(self, conv_id: str, window: int) -> list[dict[str, Any]]:
        msgs = self._conv(conv_id)["messages"][-window:]
        return [{"role": m["role"], "content": m["content"]} for m in msgs]

    def get_summary(self, conv_id: str) -> str:
        return self._conv(conv_id).get("summary", "")

    def set_summary(self, conv_id: str, text: str) -> None:
        self._conv(conv_id)["summary"] = text
        self._save()

    def list_conversations(self, user_id: str) -> list[dict[str, Any]]:
        return [
            {"conversation_id": c["conversation_id"], "title": c["title"],
             "message_count": len(c["messages"])}
            for c in self._db.values() if c["user_id"] == user_id
        ]
