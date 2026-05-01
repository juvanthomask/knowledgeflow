from __future__ import annotations

import os
import time
from functools import wraps

from knowledgeflow.observability.logging_config import get_logger
from knowledgeflow.observability.metrics import NODE_LATENCY_SECONDS


logger = get_logger(__name__)


def setup_langsmith(api_key: str, project: str) -> bool:
    if not api_key:
        return False
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGSMITH_PROJECT"] = project
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = project
    os.environ["LANGCHAIN_API_KEY"] = api_key
    return True


def trace_node(node_name: str):
    def decorator(fn):
        @wraps(fn)
        def wrapper(state, *args, **kwargs):
            logger.info(
                "node_started",
                node=node_name,
                query=state.get("query"),
                retry_count=state.get("retry_count", 0),
            )
            started = time.perf_counter()
            try:
                result = fn(state, *args, **kwargs)
                duration = time.perf_counter() - started
                NODE_LATENCY_SECONDS.labels(node=node_name).observe(duration)
                logger.info("node_completed", node=node_name, duration_seconds=duration)
                return result
            except Exception as exc:
                duration = time.perf_counter() - started
                NODE_LATENCY_SECONDS.labels(node=node_name).observe(duration)
                logger.error(
                    "node_failed",
                    node=node_name,
                    duration_seconds=duration,
                    error=str(exc),
                )
                raise

        return wrapper

    return decorator

