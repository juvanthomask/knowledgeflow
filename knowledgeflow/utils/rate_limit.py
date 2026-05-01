from __future__ import annotations

import time

from knowledgeflow.observability.logging_config import get_logger


logger = get_logger(__name__)


def _is_rate_limit_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code in {429, 503}:
        return True
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) in {429, 503}:
        return True
    message = str(exc).lower()
    return "rate limit" in message or "too many requests" in message or "429" in message


def run_with_rate_limit_backoff(func, *args, max_attempts: int = 3, cooldown_seconds: int = 60, **kwargs):
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            if not _is_rate_limit_error(exc) or attempt == max_attempts:
                raise
            logger.warning(
                "rate_limit_retry",
                attempt=attempt,
                max_attempts=max_attempts,
                cooldown_seconds=cooldown_seconds,
                error=str(exc),
            )
            time.sleep(cooldown_seconds)
    if last_exc:
        raise last_exc

