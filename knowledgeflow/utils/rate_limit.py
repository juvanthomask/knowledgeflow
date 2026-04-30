"""Helpers for backing off when the GitHub Models endpoint rate limits us."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

from openai import OpenAIError

from knowledgeflow.observability.logging_config import get_logger

T = TypeVar("T")

logger = get_logger(__name__)


def _parse_retry_after_seconds(exc: Exception) -> float | None:
    """Extract a retry delay from an OpenAI-style exception, if present."""

    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None

    retry_after_ms = headers.get("retry-after-ms")
    if retry_after_ms is not None:
        try:
            return float(retry_after_ms) / 1000
        except (TypeError, ValueError):
            pass

    retry_after = headers.get("retry-after")
    if retry_after is None:
        return None

    try:
        return float(retry_after)
    except (TypeError, ValueError):
        return None


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True when the exception represents a 429-style rate limit."""

    status_code = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    response_status = getattr(response, "status_code", None)
    return (
        isinstance(exc, OpenAIError)
        and (status_code == 429 or response_status == 429)
    )


def run_with_rate_limit_backoff(
    operation: Callable[[], T],
    *,
    label: str,
    min_delay_seconds: float = 60.0,
    max_attempts: int = 3,
) -> T:
    """Run an operation and sleep before retrying if the API returns 429.

    The OpenAI SDK retries quickly by default. That is fine for transient
    transport errors, but it is the wrong behaviour once the server is already
    telling us to slow down. This helper enforces a hard minimum cooldown so we
    stop hammering the endpoint as soon as a rate limit is reached.
    """

    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return operation()
        except Exception as exc:  # noqa: BLE001 - we narrow below.
            if not _is_rate_limit_error(exc):
                raise
            last_error = exc
            if attempt == max_attempts:
                raise

            retry_after = _parse_retry_after_seconds(exc) or 0.0
            sleep_seconds = max(min_delay_seconds, retry_after)
            logger.warning(
                "rate_limited",
                label=label,
                attempt=attempt,
                max_attempts=max_attempts,
                sleep_seconds=sleep_seconds,
            )
            time.sleep(sleep_seconds)

    if last_error is not None:
        raise last_error
    raise RuntimeError(f"{label} failed without producing a result.")
