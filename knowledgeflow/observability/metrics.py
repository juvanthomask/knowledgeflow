"""Prometheus metrics for KnowledgeFlow."""

from __future__ import annotations

import threading

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, start_http_server

from knowledgeflow.observability.logging_config import get_logger

logger = get_logger(__name__)

REGISTRY = CollectorRegistry()

QUERIES_TOTAL = Counter(
    "knowledgeflow_queries_total",
    "Total user queries handled by KnowledgeFlow.",
    ["query_type", "status"],
    registry=REGISTRY,
)

RETRIES_TOTAL = Counter(
    "knowledgeflow_retries_total",
    "Total query rewrite retries.",
    registry=REGISTRY,
)

LLM_CALLS_TOTAL = Counter(
    "knowledgeflow_llm_calls_total",
    "Total LLM calls by graph node.",
    ["node"],
    registry=REGISTRY,
)

TOKENS_USED_TOTAL = Counter(
    "knowledgeflow_tokens_used_total",
    "Total prompt and completion tokens used by graph node.",
    ["node", "token_type"],
    registry=REGISTRY,
)

QUERY_LATENCY_SECONDS = Histogram(
    "knowledgeflow_query_latency_seconds",
    "End-to-end query latency in seconds.",
    buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
    registry=REGISTRY,
)

NODE_LATENCY_SECONDS = Histogram(
    "knowledgeflow_node_latency_seconds",
    "LangGraph node latency in seconds.",
    ["node"],
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0],
    registry=REGISTRY,
)

RETRIEVAL_CHUNK_COUNT = Histogram(
    "knowledgeflow_retrieval_chunk_count",
    "Number of chunks returned per retrieval.",
    buckets=[1, 3, 5, 8, 10, 15],
    registry=REGISTRY,
)

CONFIDENCE_SCORE = Gauge(
    "knowledgeflow_confidence_score",
    "Most recent self-critique confidence score.",
    registry=REGISTRY,
)

CHUNKS_IN_STORE = Gauge(
    "knowledgeflow_chunks_in_store",
    "Total vectors in the local Chroma store.",
    registry=REGISTRY,
)

CACHE_HIT_RATIO = Gauge(
    "knowledgeflow_cache_hit_ratio",
    "Current in-memory cache hit ratio.",
    registry=REGISTRY,
)


def start_metrics_server(port: int) -> None:
    """Start a daemon-thread Prometheus HTTP server."""

    def run_server() -> None:
        """Bind the metrics server and log instead of crashing on bind failure."""

        try:
            start_http_server(port, registry=REGISTRY)
        except OSError as exc:
            logger.warning("metrics_server_start_failed", port=port, error=str(exc))

    thread = threading.Thread(
        target=run_server,
        daemon=True,
    )
    thread.start()
