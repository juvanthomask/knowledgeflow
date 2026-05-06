from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from knowledgeflow import __version__
from knowledgeflow.agent.graph import build_graph
from knowledgeflow.chat import make_session_store
from knowledgeflow.chat.ui import build_chat_ui_html
from knowledgeflow.chat.router import router as chat_router
from knowledgeflow.config import load_config
from knowledgeflow.ingestion.embedder import build_embedder
from knowledgeflow.observability.logging_config import get_logger, setup_logging
from knowledgeflow.observability.metrics import start_metrics_server
from knowledgeflow.observability.tracing import setup_langsmith
from knowledgeflow.retrieval.retriever import Retriever
from knowledgeflow.storage.cache import TTLCache
from knowledgeflow.storage.database import get_engine, init_db
from knowledgeflow.storage.vector_store import VectorStore


logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes and tears down application infrastructure for the FastAPI app."""

    config = load_config()
    setup_logging(config.log_level)
    start_metrics_server(config.metrics_port)
    setup_langsmith(config.langsmith_api_key, config.langsmith_project)

    embedder = build_embedder(config)
    vector_store = VectorStore(config, embedder)
    cache = TTLCache(ttl_seconds=config.cache_ttl)
    retriever = Retriever(config, vector_store, cache)
    graph = build_graph(config, retriever, cache)
    engine = get_engine(config.database_url)
    init_db(engine)
    session_store = make_session_store(config)

    app.state.config = config
    app.state.embedder = embedder
    app.state.vector_store = vector_store
    app.state.cache = cache
    app.state.retriever = retriever
    app.state.graph = graph
    app.state.engine = engine
    app.state.session_store = session_store

    logger.info("api_startup_complete", version=__version__)
    try:
        yield
    finally:
        logger.info("api_shutdown_complete", version=__version__)


app = FastAPI(title="KnowledgeFlow API", version=__version__, lifespan=lifespan)
app.include_router(chat_router)


@app.get("/health")
async def health() -> dict[str, str]:
    """Returns a simple health check payload."""

    return {"status": "ok", "version": __version__}


@app.get("/metrics")
async def metrics() -> PlainTextResponse:
    """Returns Prometheus metrics in the standard text exposition format."""

    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/", response_class=HTMLResponse)
async def chat_ui() -> HTMLResponse:
    """Returns the browser chat interface for KnowledgeFlow."""

    return HTMLResponse(build_chat_ui_html(__version__))


@app.get("/ui", response_class=HTMLResponse)
async def chat_ui_alias() -> HTMLResponse:
    """Returns the browser chat interface under a stable alias path."""

    return await chat_ui()


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    """Logs unhandled exceptions and returns a structured error response."""

    logger.exception("unhandled_exception", error=str(exc))
    return JSONResponse(
        status_code=500,
        content={"error": "Internal Server Error", "detail": str(exc)},
    )
