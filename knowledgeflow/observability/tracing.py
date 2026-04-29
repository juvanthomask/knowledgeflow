"""LangSmith setup and lightweight node tracing helpers."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from functools import wraps
from typing import Any

from knowledgeflow.observability.logging_config import get_logger
from knowledgeflow.observability.metrics import NODE_LATENCY_SECONDS

logger = get_logger(__name__)


def setup_langsmith(api_key: str, project: str) -> bool:
    """Configure LangSmith through environment variables if an API key exists."""

    if not api_key:
        return False
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGSMITH_PROJECT"] = project
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = project
    os.environ["LANGCHAIN_API_KEY"] = api_key
    return True


def trace_node(node_name: str) -> Callable[[Callable[..., dict[str, Any]]], Callable[..., dict[str, Any]]]:
    """Decorate a LangGraph node with structured logs and latency metrics."""

    def decorator(func: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        """Wrap one concrete node function."""

        @wraps(func)
        def wrapper(state: dict[str, Any]) -> dict[str, Any]:
            """Run the node while recording timing and failures."""

            start = time.perf_counter()
            logger.info(
                "node_started",
                node=node_name,
                query=state.get("query", ""),
                retry_count=state.get("retry_count", 0),
            )
            try:
                result = func(state)
            except (ValueError, RuntimeError, KeyError, TypeError) as exc:
                duration_ms = (time.perf_counter() - start) * 1000
                logger.exception(
                    "node_failed",
                    node=node_name,
                    duration_ms=duration_ms,
                    error=str(exc),
                )
                raise
            duration_seconds = time.perf_counter() - start
            NODE_LATENCY_SECONDS.labels(node=node_name).observe(duration_seconds)
            logger.info(
                "node_completed",
                node=node_name,
                duration_ms=duration_seconds * 1000,
                output_keys=list(result.keys()),
            )
            return result

        return wrapper

    return decorator
