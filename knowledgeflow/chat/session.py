from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol, runtime_checkable


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(slots=True)
class ChatMessage:
    """Represents a single chat message in a session history."""

    role: str
    content: str
    timestamp: datetime = field(default_factory=_utcnow)


@dataclass(slots=True)
class ChatSession:
    """Represents a chat session and its ordered message history."""

    session_id: str
    messages: list[ChatMessage] = field(default_factory=list)
    created_at: datetime = field(default_factory=_utcnow)
    updated_at: datetime = field(default_factory=_utcnow)


@runtime_checkable
class SessionStore(Protocol):
    """Defines the persistence interface for chat sessions."""

    def get(self, session_id: str) -> ChatSession | None:
        """Returns the stored session for a given identifier, if present."""

    def save(self, session: ChatSession) -> None:
        """Persists a session and refreshes its expiry."""

    def delete(self, session_id: str) -> None:
        """Deletes a session if it exists."""

    def exists(self, session_id: str) -> bool:
        """Returns whether a session is currently stored."""
