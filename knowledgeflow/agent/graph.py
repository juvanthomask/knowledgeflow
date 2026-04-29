"""LangGraph construction for the KnowledgeFlow agent.

Why LangGraph instead of a simple chain?

A chain is linear: A->B->C, always.
A graph has conditional edges - it can loop, branch, and retry
based on runtime state. This matters because retrieval quality
is not deterministic: sometimes the first retrieval misses,
and we need logic to detect and recover from that.
LangGraph makes that control flow explicit and inspectable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from knowledgeflow.agent.nodes import (
    make_answer_generator,
    make_query_rewriter,
    make_query_router,
    make_retriever_node,
    make_self_critique,
)
from knowledgeflow.agent.state import AgentState
from knowledgeflow.config import Config
from knowledgeflow.observability.logging_config import get_logger
from knowledgeflow.retrieval.retriever import Retriever
from knowledgeflow.storage.cache import InMemoryCache

logger = get_logger(__name__)


def build_graph(config: Config, retriever: Retriever, cache: InMemoryCache) -> Any:
    """Build, compile, diagram, and return the KnowledgeFlow LangGraph."""

    _ = cache
    graph = StateGraph(AgentState)

    router_fn = make_query_router(config)
    ret_fn = make_retriever_node(retriever)
    answer_fn = make_answer_generator(config)
    critique_fn = make_self_critique(config)
    rewriter_fn = make_query_rewriter(config)

    graph.add_node("query_router", router_fn)
    graph.add_node("retriever", ret_fn)
    graph.add_node("answer_generator", answer_fn)
    graph.add_node("self_critique", critique_fn)
    graph.add_node("query_rewriter", rewriter_fn)

    graph.add_edge(START, "query_router")
    graph.add_edge("query_router", "retriever")
    graph.add_edge("retriever", "answer_generator")
    graph.add_edge("answer_generator", "self_critique")
    graph.add_edge("query_rewriter", "retriever")

    def should_retry(state: AgentState) -> str:
        """Return rewrite when confidence is low and retries remain."""

        if (
            state["confidence_score"] < config.confidence_threshold
            and state["retry_count"] < config.max_retries
        ):
            return "rewrite"
        return "done"

    graph.add_conditional_edges(
        "self_critique",
        should_retry,
        {"rewrite": "query_rewriter", "done": END},
    )

    compiled = graph.compile()
    mermaid = compiled.get_graph().draw_mermaid()
    graph_doc = Path("docs/agent_graph.md")
    graph_doc.parent.mkdir(parents=True, exist_ok=True)
    graph_doc.write_text(
        f"# KnowledgeFlow Agent Graph\n\n```mermaid\n{mermaid}\n```\n",
        encoding="utf-8",
    )
    logger.info("agent_graph_diagram_written", path=str(graph_doc))
    return compiled
