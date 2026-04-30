"""Streamlit web interface for KnowledgeFlow."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import streamlit as st
from sqlalchemy.orm import Session

from knowledgeflow.agent.graph import build_graph
from knowledgeflow.agent.state import AgentState
from knowledgeflow.config import Config, load_config
from knowledgeflow.ingestion.embedder import EmbedderService
from knowledgeflow.ingestion.loader import DocumentLoader
from knowledgeflow.ingestion.splitter import ChunkSplitter
from knowledgeflow.observability.logging_config import get_logger, setup_logging
from knowledgeflow.observability.metrics import QUERIES_TOTAL, QUERY_LATENCY_SECONDS, start_metrics_server
from knowledgeflow.observability.tracing import setup_langsmith
from knowledgeflow.retrieval.retriever import Retriever
from knowledgeflow.storage.cache import InMemoryCache
from knowledgeflow.storage.database import init_db, log_query
from knowledgeflow.storage.vector_store import VectorStore

logger = get_logger(__name__)


def initialise_page() -> None:
    """Configure Streamlit page layout and local visual styling."""

    st.set_page_config(page_title="KnowledgeFlow", page_icon="KF", layout="wide")
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1180px;
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            border: 1px solid #d8dde6;
            border-radius: 8px;
            padding: 0.65rem 0.8rem;
            background: #fbfcfe;
        }
        div[data-testid="stChatMessage"] {
            border-radius: 8px;
        }
        .source-row {
            border-left: 3px solid #4f8cff;
            padding: 0.3rem 0 0.3rem 0.7rem;
            margin: 0.3rem 0;
            color: #263445;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_runtime() -> tuple[Config, Any, bool]:
    """Load config, initialise logging/tracing/metrics, and create the database."""

    config = load_config()
    setup_logging(config.log_level)
    try:
        start_metrics_server(config.metrics_port)
    except OSError:
        logger.warning("metrics_server_already_running", port=config.metrics_port)
    tracing_enabled = setup_langsmith(config.langsmith_api_key, config.langsmith_project)
    engine = init_db(config.database_url)
    logger.info("streamlit_runtime_initialised", tracing_enabled=tracing_enabled)
    return config, engine, tracing_enabled


@st.cache_resource(show_spinner=False)
def get_vector_store(config: Config) -> VectorStore:
    """Create one persistent Chroma vector-store wrapper for the Streamlit process."""

    embedder = EmbedderService(config)
    return VectorStore(config, embedder)


@st.cache_resource(show_spinner=False)
def get_cache(ttl_seconds: int) -> InMemoryCache:
    """Create one in-memory cache shared across Streamlit reruns."""

    return InMemoryCache(ttl_seconds)


def ingest_documents(config: Config, vector_store: VectorStore) -> tuple[int, int]:
    """Load local docs, split them, and add chunks to Chroma."""

    loader = DocumentLoader(config)
    splitter = ChunkSplitter(config)
    docs = loader.load_directory(Path(config.docs_dir))
    chunks = splitter.split(docs)
    vector_store.add_documents(chunks)
    logger.info("streamlit_ingest_completed", docs_loaded=len(docs), chunks_stored=len(chunks))
    return len(docs), len(chunks)


def run_question(config: Config, engine: Any, vector_store: VectorStore, question: str) -> dict[str, Any]:
    """Run one question through the same LangGraph path used by the CLI."""

    cache = get_cache(config.cache_ttl)
    retriever = Retriever(vector_store, cache, config)
    agent = build_graph(config, retriever, cache)
    initial_state: AgentState = {
        "query": question,
        "original_query": question,
        "query_type": "",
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

    start = time.perf_counter()
    final_state = agent.invoke(initial_state)
    latency_ms = (time.perf_counter() - start) * 1000
    final_state["latency_ms"] = latency_ms
    QUERY_LATENCY_SECONDS.observe(latency_ms / 1000)
    QUERIES_TOTAL.labels(query_type=final_state["query_type"], status="success").inc()
    with Session(engine) as session:
        log_query(session, final_state, latency_ms)
    return final_state


def render_header(config: Config, vector_store: VectorStore, tracing_enabled: bool) -> None:
    """Render app title and current local runtime status."""

    vector_count = vector_store._count_vectors()
    st.title("KnowledgeFlow")
    st.caption("Local RAG over Markdown and PDF documents, powered by Chroma, SQLite, LangGraph, and GitHub Models.")
    col_a, col_b, col_c, col_d, col_e = st.columns(5)
    col_a.metric("Vectors", f"{vector_count}")
    col_b.metric("Model", config.model_name)
    col_c.metric("Vector DB", config.vector_store_backend)
    col_d.metric("Metrics", f":{config.metrics_port}")
    col_e.metric("LangSmith", "On" if tracing_enabled else "Off")


def render_sources(sources: list[dict[str, Any]]) -> None:
    """Show source chunks used by the answer."""

    if not sources:
        st.caption("No sources returned.")
        return
    for source in sources:
        st.markdown(
            (
                "<div class='source-row'>"
                f"<strong>{source['source']}</strong> "
                f"(chunk {source['chunk_index']}, {source['char_count']} chars)"
                "</div>"
            ),
            unsafe_allow_html=True,
        )


def render_chat_history() -> None:
    """Replay previous questions and answers from Streamlit session state."""

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("meta"):
                meta = message["meta"]
                st.caption(
                    f"Type: {meta['query_type']} | "
                    f"Confidence: {meta['confidence_score']:.2f} | "
                    f"Retries: {meta['retry_count']} | "
                    f"Latency: {meta['latency_ms']:.0f}ms"
                )
                with st.expander("Sources"):
                    render_sources(meta["sources"])
                if message.get("debug_context"):
                    with st.expander("Retrieved context"):
                        st.code(message["debug_context"], language="markdown")


def render_sidebar(config: Config, vector_store: VectorStore) -> bool:
    """Render ingestion and debug controls in the sidebar."""

    with st.sidebar:
        st.header("Documents")
        st.write(f"Folder: `{config.docs_dir}`")
        debug_context = st.toggle("Show retrieved context", value=False)
        if st.button("Ingest documents", use_container_width=True):
            with st.spinner("Loading, chunking, and embedding documents..."):
                docs_loaded, chunks_stored = ingest_documents(config, vector_store)
            st.success(f"Loaded {docs_loaded} docs and stored {chunks_stored} chunks.")
            st.rerun()
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        st.divider()
        st.header("Observability")
        st.write(f"Metrics: `http://localhost:{config.metrics_port}/metrics`")
        if config.langsmith_api_key:
            st.success("LangSmith tracing is enabled.")
            st.write(f"Project: `{config.langsmith_project}`")
        else:
            st.caption("LangSmith is off because LANGSMITH_API_KEY is empty.")
    return debug_context


def main() -> None:
    """Run the Streamlit application."""

    initialise_page()
    config, engine, tracing_enabled = load_runtime()
    vector_store = get_vector_store(config)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    render_header(config, vector_store, tracing_enabled)
    debug_context = render_sidebar(config, vector_store)

    if vector_store.is_empty():
        st.warning("The vector store is empty. Use the sidebar button to ingest documents first.")

    render_chat_history()
    question = st.chat_input("Ask about the ingested documents")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    if vector_store.is_empty():
        answer = "The vector store is empty. Ingest documents from the sidebar first."
        st.session_state.messages.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)
        return

    with st.chat_message("assistant"):
        with st.spinner("Retrieving, answering, and checking confidence..."):
            final_state = run_question(config, engine, vector_store, question)
        st.markdown(final_state["final_answer"])
        st.caption(
            f"Type: {final_state['query_type']} | "
            f"Confidence: {final_state['confidence_score']:.2f} | "
            f"Retries: {final_state['retry_count']} | "
            f"Latency: {final_state['latency_ms']:.0f}ms"
        )
        with st.expander("Sources"):
            render_sources(final_state["sources"])
        if debug_context:
            with st.expander("Retrieved context"):
                st.code(final_state["context"], language="markdown")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": final_state["final_answer"],
            "meta": {
                "query_type": final_state["query_type"],
                "confidence_score": final_state["confidence_score"],
                "retry_count": final_state["retry_count"],
                "latency_ms": final_state["latency_ms"],
                "sources": final_state["sources"],
            },
            "debug_context": final_state["context"] if debug_context else "",
        }
    )


if __name__ == "__main__":
    main()
