from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone
from threading import RLock

try:
    import redis
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    redis = None

from knowledgeflow.chat.session import ChatMessage, ChatSession, SessionStore
from knowledgeflow.config import Config
from knowledgeflow.observability.logging_config import get_logger


logger = get_logger(__name__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _serialize_message(message: ChatMessage) -> dict[str, str]:
    return {
        "role": message.role,
        "content": message.content,
        "timestamp": message.timestamp.isoformat(),
    }


def _deserialize_message(payload: dict[str, str]) -> ChatMessage:
    return ChatMessage(
        role=payload["role"],
        content=payload["content"],
        timestamp=datetime.fromisoformat(payload["timestamp"]),
    )


def _serialize_session(session: ChatSession) -> str:
    payload = {
        "session_id": session.session_id,
        "messages": [_serialize_message(message) for message in session.messages],
        "created_at": session.created_at.isoformat(),
        "updated_at": session.updated_at.isoformat(),
    }
    return json.dumps(payload)


def _deserialize_session(raw: str) -> ChatSession:
    payload = json.loads(raw)
    return ChatSession(
        session_id=payload["session_id"],
        messages=[_deserialize_message(message) for message in payload.get("messages", [])],
        created_at=datetime.fromisoformat(payload["created_at"]),
        updated_at=datetime.fromisoformat(payload["updated_at"]),
    )


class InMemorySessionStore(SessionStore):
    """Stores sessions in process memory for local development and fallback use."""

    def __init__(self, ttl_seconds: int):
        self._ttl_seconds = int(ttl_seconds)
        self._lock = RLock()
        self._sessions: dict[str, tuple[ChatSession, datetime]] = {}

    def _is_expired(self, expires_at: datetime) -> bool:
        return _utcnow() >= expires_at

    def _purge_if_expired(self, session_id: str) -> None:
        entry = self._sessions.get(session_id)
        if entry is None:
            return
        _, expires_at = entry
        if self._is_expired(expires_at):
            self._sessions.pop(session_id, None)

    def get(self, session_id: str) -> ChatSession | None:
        """Returns a deep-copied session if it exists and has not expired."""

        with self._lock:
            self._purge_if_expired(session_id)
            entry = self._sessions.get(session_id)
            if entry is None:
                return None
            session, _ = entry
            return copy.deepcopy(session)

    def save(self, session: ChatSession) -> None:
        """Persists a deep copy of a session with a refreshed expiry."""

        with self._lock:
            session = copy.deepcopy(session)
            session.updated_at = _utcnow()
            self._sessions[session.session_id] = (
                session,
                _utcnow() + timedelta(seconds=self._ttl_seconds),
            )

    def delete(self, session_id: str) -> None:
        """Deletes a session from the in-memory store."""

        with self._lock:
            self._sessions.pop(session_id, None)

    def exists(self, session_id: str) -> bool:
        """Returns whether a non-expired session exists in memory."""

        with self._lock:
            self._purge_if_expired(session_id)
            return session_id in self._sessions


class RedisSessionStore(SessionStore):
    """Stores sessions in Redis and falls back to memory when Redis is unavailable."""

    def __init__(self, redis_url: str, ttl_seconds: int):
        self._redis_url = redis_url
        self._ttl_seconds = int(ttl_seconds)
        self._fallback = InMemorySessionStore(ttl_seconds)
        self._client: redis.Redis | None = None
        self._available = False

        if redis is None:
            logger.warning("redis_dependency_missing", redis_url=redis_url)
            return

        try:
            client = redis.from_url(redis_url, decode_responses=True)
            client.ping()
            self._client = client
            self._available = True
        except Exception as exc:
            logger.warning("redis_session_store_unavailable", redis_url=redis_url, error=str(exc))

    def _degrade(self, exc: Exception) -> None:
        self._available = False
        logger.warning("redis_session_store_fallback", redis_url=self._redis_url, error=str(exc))

    def _key(self, session_id: str) -> str:
        return f"chat_session:{session_id}"

    def get(self, session_id: str) -> ChatSession | None:
        """Returns a session from Redis or the fallback store."""

        if not self._available or self._client is None:
            return self._fallback.get(session_id)

        try:
            raw = self._client.get(self._key(session_id))
            if raw is None:
                return None
            return _deserialize_session(raw)
        except Exception as exc:
            self._degrade(exc)
            return self._fallback.get(session_id)

    def save(self, session: ChatSession) -> None:
        """Persists a session to Redis or the fallback store with TTL."""

        session.updated_at = _utcnow()
        if not self._available or self._client is None:
            self._fallback.save(session)
            return

        try:
            self._client.set(self._key(session.session_id), _serialize_session(session), ex=self._ttl_seconds)
        except Exception as exc:
            self._degrade(exc)
            self._fallback.save(session)

    def delete(self, session_id: str) -> None:
        """Deletes a session from Redis or the fallback store."""

        if not self._available or self._client is None:
            self._fallback.delete(session_id)
            return

        try:
            self._client.delete(self._key(session_id))
        except Exception as exc:
            self._degrade(exc)
            self._fallback.delete(session_id)

    def exists(self, session_id: str) -> bool:
        """Returns whether Redis or the fallback store contains a session."""

        if not self._available or self._client is None:
            return self._fallback.exists(session_id)

        try:
            return bool(self._client.exists(self._key(session_id)))
        except Exception as exc:
            self._degrade(exc)
            return self._fallback.exists(session_id)


def make_session_store(config: Config) -> SessionStore:
    """Builds the appropriate session store for the configured environment."""

    if config.redis_url:
        return RedisSessionStore(config.redis_url, config.session_ttl_seconds)
    return InMemorySessionStore(config.session_ttl_seconds)
