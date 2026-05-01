from __future__ import annotations

from typing import TypedDict


class AgentState(TypedDict, total=False):
    query: str
    original_query: str
    query_type: str
    retrieved_chunks: list
    context: str
    answer: str
    confidence_score: float
    critique_reasoning: str
    retry_count: int
    sources: list
    final_answer: str
    latency_ms: float


def initial_state(query: str) -> AgentState:
    return {
        "query": query,
        "original_query": query,
        "query_type": "factual",
        "retrieved_chunks": [],
        "context": "",
        "answer": "",
        "confidence_score": 0.0,
        "critique_reasoning": "",
        "retry_count": 0,
        "sources": [],
        "final_answer": "",
        "latency_ms": 0.0,
    }

