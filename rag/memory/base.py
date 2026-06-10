"""Storage-agnostic conversation memory interface.

Dev uses a JSON file; production implements this same interface on Mongo/Postgres.
Persistence is owned by the caller — this defines the contract.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any


class MemoryStore(ABC):
    @abstractmethod
    def create_conversation(self, user_id: str, title: str) -> str:
        """Create a conversation, return conv_id."""

    @abstractmethod
    def add_message(self, conv_id: str, role: str, content: str) -> None:
        """Append a message (role in {'user','assistant'})."""

    @abstractmethod
    def get_recent(self, conv_id: str, window: int) -> list[dict[str, Any]]:
        """Return last `window` messages as [{role, content}] (no timestamps)."""

    @abstractmethod
    def get_summary(self, conv_id: str) -> str:
        """Current rolling summary ('' if none yet)."""

    @abstractmethod
    def set_summary(self, conv_id: str, text: str) -> None:
        """Overwrite the rolling summary."""

    @abstractmethod
    def list_conversations(self, user_id: str) -> list[dict[str, Any]]:
        """[{conversation_id, title, message_count}] for a user."""
