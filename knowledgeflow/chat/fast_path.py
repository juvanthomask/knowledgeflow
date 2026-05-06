from __future__ import annotations

import re
from typing import Final


_GREETING_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"^(hi|hello|hey|hiya|howdy|greetings)\s*[!?.]*$", re.IGNORECASE),
    re.compile(r"^(hi|hello|hey|hiya|howdy|greetings)\s+there\s*[!?.]*$", re.IGNORECASE),
    re.compile(r"^good\s+(morning|afternoon|evening|day)\s*[!?.]*$", re.IGNORECASE),
)

_GREETING_RESPONSE: Final[str] = "Hello. How can I help?"


def is_greeting_message(message: str) -> bool:
    """Returns True when the message is a simple greeting that can bypass retrieval."""

    normalized = " ".join(message.strip().split())
    if not normalized:
        return False
    return any(pattern.match(normalized) for pattern in _GREETING_PATTERNS)


def build_greeting_response() -> dict[str, object]:
    """Returns a ready-to-serve greeting response payload for the graph."""

    return {
        "query_type": "greeting",
        "retrieved_chunks": [],
        "context": "",
        "answer": _GREETING_RESPONSE,
        "final_answer": _GREETING_RESPONSE,
        "confidence_score": 1.0,
        "critique_reasoning": "",
        "retry_count": 0,
        "sources": [],
    }

