from __future__ import annotations

from time import perf_counter
from uuid import uuid4

import streamlit as st

from knowledgeflow.agent.graph import build_graph, initial_state
from knowledgeflow.config import load_config
from knowledgeflow.ingestion.embedder import build_embedder
from knowledgeflow.observability.logging_config import setup_logging
from knowledgeflow.observability.metrics import start_metrics_server
from knowledgeflow.observability.tracing import setup_langsmith
from knowledgeflow.retrieval.retriever import Retriever
from knowledgeflow.storage.cache import TTLCache
from knowledgeflow.storage.vector_store import VectorStore


st.set_page_config(page_title="KnowledgeFlow", layout="wide")


@st.cache_resource
def runtime():
    config = load_config()
    setup_logging(config.log_level)
    start_metrics_server(config.metrics_port)
    setup_langsmith(config.langsmith_api_key, config.langsmith_project)
    embedder = build_embedder(config)
    vector_store = VectorStore(config, embedder)
    cache = TTLCache(ttl_seconds=config.cache_ttl)
    retriever = Retriever(config, vector_store, cache)
    graph = build_graph(config, retriever, cache)
    return config, graph


config, graph = runtime()

st.title("KnowledgeFlow")
question = st.text_input("Question")
debug = st.checkbox("Debug")


def _chunk_output(chunk) -> str:
    metadata = getattr(chunk, "metadata", {}) or {}
    source = metadata.get("source", "unknown")
    parent_index = metadata.get("parent_index", "unknown")
    chunk_index = metadata.get("chunk_index", "unknown")
    return f"{source} (parent_index={parent_index}, chunk_index={chunk_index})"

if st.button("Run") and question:
    run_id = uuid4()
    started = perf_counter()
    state = graph.invoke(initial_state(question), config={"run_id": run_id})
    latency_ms = (perf_counter() - started) * 1000.0
    st.metric("Latency ms", f"{latency_ms:.0f}")
    st.write(state.get("final_answer", ""))
    st.json(state if debug else {
        "query_type": state.get("query_type"),
        "confidence_score": state.get("confidence_score"),
        "sources": state.get("sources", []),
    })
    retrieved_chunks = state.get("retrieved_chunks", [])
    if retrieved_chunks:
        st.subheader("Retrieved chunks")
        st.write([_chunk_output(chunk) for chunk in retrieved_chunks])
