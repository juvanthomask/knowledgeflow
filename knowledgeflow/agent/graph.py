from __future__ import annotations

from pathlib import Path

from langgraph.graph import END, START, StateGraph

from knowledgeflow.agent.nodes import (
    make_answer_generator,
    make_greeting_responder,
    make_fast_path_router,
    make_query_rewriter,
    make_query_router,
    make_retriever_node,
    make_self_critique,
)
from knowledgeflow.agent.state import AgentState, initial_state


def build_graph(config, retriever, cache):
    builder = StateGraph(AgentState)

    builder.add_node("fast_path_router", make_fast_path_router())
    builder.add_node("greeting_responder", make_greeting_responder())
    builder.add_node("query_router", make_query_router(config))
    builder.add_node("retriever", make_retriever_node(config, retriever))
    builder.add_node("answer_generator", make_answer_generator(config))
    builder.add_node("self_critique", make_self_critique(config))
    builder.add_node("query_rewriter", make_query_rewriter(config))

    builder.add_edge(START, "fast_path_router")
    builder.add_conditional_edges(
        "fast_path_router",
        lambda state: "greeting_responder" if state.get("fast_path") == "greeting" else "query_router",
        ["greeting_responder", "query_router"],
    )
    builder.add_edge("greeting_responder", END)
    builder.add_edge("query_router", "retriever")
    builder.add_edge("retriever", "answer_generator")
    builder.add_edge("answer_generator", "self_critique")

    def should_retry(state: AgentState) -> str:
        confidence = float(state.get("confidence_score", 0.0))
        retries = int(state.get("retry_count", 0))
        if confidence < config.confidence_threshold and retries < config.max_retries:
            return "query_rewriter"
        return END

    builder.add_conditional_edges("self_critique", should_retry, ["query_rewriter", END])
    builder.add_edge("query_rewriter", "retriever")

    graph = builder.compile()

    docs_dir = Path("docs")
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "agent_graph.md").write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
    return graph


__all__ = ["build_graph", "initial_state"]
