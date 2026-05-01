from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram, start_http_server


NODE_LATENCY_SECONDS = Histogram(
    "knowledgeflow_node_latency_seconds",
    "Latency of LangGraph nodes",
    ["node"],
)
LLM_PROMPT_TOKENS_TOTAL = Counter(
    "knowledgeflow_llm_prompt_tokens_total",
    "Prompt tokens used by the LLM",
)
LLM_COMPLETION_TOKENS_TOTAL = Counter(
    "knowledgeflow_llm_completion_tokens_total",
    "Completion tokens used by the LLM",
)
LLM_TOTAL_TOKENS_TOTAL = Counter(
    "knowledgeflow_llm_total_tokens_total",
    "Total tokens used by the LLM",
)
CHUNKS_IN_STORE = Gauge(
    "knowledgeflow_chunks_in_store",
    "Chunks currently stored in Qdrant",
)

_SERVER_STARTED = False


def start_metrics_server(port: int) -> None:
    global _SERVER_STARTED
    if _SERVER_STARTED:
        return
    try:
        start_http_server(port)
        _SERVER_STARTED = True
    except OSError:
        _SERVER_STARTED = True

