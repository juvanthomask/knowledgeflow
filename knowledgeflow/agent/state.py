"""Typed state passed between LangGraph nodes."""

from __future__ import annotations

from typing import TypedDict


class AgentState(TypedDict):
    """Single object that flows through every LangGraph node."""

    query: str
    # Current query - may be rewritten by query_rewriter.
    # Written by: query_rewriter | Read by: retriever, answer_generator.

    original_query: str
    # User's original question - never modified after initialisation.
    # Written by: main.py init | Read by: answer_generator, self_critique.

    query_type: str
    # One of: factual | summarisation | multi_hop.
    # Written by: query_router | Read by: answer_generator.

    retrieved_chunks: list
    # LangChain Document objects from the vector store.
    # Written by: retriever | Read by: self_critique.

    context: str
    # Formatted string of retrieved chunks ready for LLM.
    # Written by: retriever | Read by: answer_generator, self_critique.

    answer: str
    # Raw LLM response from answer_generator.
    # Written by: answer_generator | Read by: self_critique.

    confidence_score: float
    # Faithfulness score from self_critique (0.0 to 1.0).
    # Written by: self_critique | Read by: graph conditional edge.

    critique_reasoning: str
    # Why self_critique gave that score - used by query_rewriter.
    # Written by: self_critique | Read by: query_rewriter.

    retry_count: int
    # Incremented by query_rewriter. Stops retries at max_retries.
    # Written by: query_rewriter | Read by: graph conditional edge.

    sources: list
    # List of {source, chunk_index, char_count} dicts.
    # Written by: retriever | Read by: main.py output.

    final_answer: str
    # Polished final response.
    # Written by: answer_generator | Read by: main.py output.

    latency_ms: float
    # End-to-end latency, set by main.py after invoke completes.
