"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass
class Config:
    """Runtime settings for KnowledgeFlow."""

    # -- GitHub Models -------------------------------------------------
    github_token: str = ""
    # Personal Access Token from github.com -> Settings -> Developer Settings.
    # Used as api_key for all LLM and embedding clients.

    github_models_base_url: str = "https://models.github.ai/inference"
    # GitHub Models API endpoint - do not change unless GitHub migrates again.

    model_name: str = "openai/gpt-4.1"
    # The openai/ prefix is required by GitHub Models routing.

    embedding_model: str = "openai/text-embedding-3-small"
    # Used for converting text chunks into vector representations.

    # -- RAG tuning ----------------------------------------------------
    chunk_size: int = 500
    # Characters per chunk. Smaller = more precise retrieval but more chunks.
    # Larger = more context per chunk but may dilute relevance.

    chunk_overlap: int = 50
    # Characters of overlap between consecutive chunks.
    # Prevents answers from being split across chunk boundaries.

    top_k: int = 5
    # Number of chunks to retrieve per query.
    # Increase for summarisation queries, decrease for factual lookups.

    chroma_persist_dir: str = "./chroma_db"
    # Where Chroma stores its local database files.

    vector_store_backend: str = "chroma"
    # Choose "chroma" for local file-based vectors or "qdrant" for Qdrant Cloud.

    qdrant_url: str = ""
    # Qdrant Cloud cluster URL, for example https://abc.eu-central.aws.cloud.qdrant.io.

    qdrant_api_key: str = ""
    # Qdrant Cloud API key. Leave empty only for unauthenticated local Qdrant.

    qdrant_collection_name: str = "knowledgeflow"
    # Collection used to store KnowledgeFlow document chunks.

    qdrant_vector_size: int = 1536
    # text-embedding-3-small produces 1536-dimensional vectors by default.

    docs_dir: str = "./docs"
    # Folder to scan for documents during ingestion.

    # -- Agent tuning --------------------------------------------------
    confidence_threshold: float = 0.75
    # Self-critique score below this triggers a query rewrite and retry.
    # Range 0.65 (fewer retries) to 0.85 (more retries, more tokens).

    max_retries: int = 2
    # Maximum rewrite+retrieval cycles before returning the best answer found.
    # Prevents infinite loops when the document does not contain the answer.

    # -- Storage -------------------------------------------------------
    database_url: str = "sqlite:///./knowledgeflow.db"
    # SQLite for local dev. Change to postgresql://... for production.
    # SQLAlchemy works identically with both - zero code changes needed.

    cache_ttl: int = 300
    # Seconds before a cached query result expires. 5 minutes default.

    # -- Observability -------------------------------------------------
    langsmith_api_key: str = ""
    # From smith.langchain.com -> Settings -> API Keys.
    # Leave empty to run without tracing. App works fine either way.

    langsmith_project: str = "knowledgeflow"

    metrics_port: int = 8001
    # Prometheus scrapes http://localhost:8001/metrics.

    log_level: str = "INFO"
    # Set to DEBUG to log full prompt content.
    # WARNING: DEBUG logs contain full document text - avoid with sensitive docs.

    api_rate_limit_cooldown_seconds: int = 60
    # Minimum wait before retrying a 429 response.
    # GitHub Models rate limits can recover on a ~1 minute boundary.

    api_rate_limit_max_attempts: int = 3
    # Total attempts for a rate-limited API call, including the first one.
    # Keeps retries bounded so a stalled provider does not hang the app forever.


def load_config() -> Config:
    """Load configuration from .env and environment variables."""

    load_dotenv()
    return Config(
        github_token=os.getenv("GITHUB_TOKEN", ""),
        github_models_base_url=os.getenv(
            "GITHUB_MODELS_BASE_URL",
            "https://models.github.ai/inference",
        ),
        model_name=os.getenv("MODEL_NAME", "openai/gpt-4.1"),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL",
            "openai/text-embedding-3-small",
        ),
        chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "50")),
        top_k=int(os.getenv("TOP_K", "5")),
        chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"),
        vector_store_backend=os.getenv("VECTOR_STORE", "chroma").lower(),
        qdrant_url=os.getenv("QDRANT_URL", ""),
        qdrant_api_key=os.getenv("QDRANT_API_KEY", ""),
        qdrant_collection_name=os.getenv("QDRANT_COLLECTION_NAME", "knowledgeflow"),
        qdrant_vector_size=int(os.getenv("QDRANT_VECTOR_SIZE", "1536")),
        docs_dir=os.getenv("DOCS_DIR", "./docs"),
        confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.75")),
        max_retries=int(os.getenv("MAX_RETRIES", "2")),
        database_url=os.getenv("DATABASE_URL", "sqlite:///./knowledgeflow.db"),
        cache_ttl=int(os.getenv("CACHE_TTL", "300")),
        langsmith_api_key=os.getenv("LANGSMITH_API_KEY", ""),
        langsmith_project=os.getenv("LANGSMITH_PROJECT", "knowledgeflow"),
        metrics_port=int(os.getenv("METRICS_PORT", "8001")),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        api_rate_limit_cooldown_seconds=int(os.getenv("API_RATE_LIMIT_COOLDOWN_SECONDS", "60")),
        api_rate_limit_max_attempts=int(os.getenv("API_RATE_LIMIT_MAX_ATTEMPTS", "3")),
    )
