from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(slots=True)
class Config:
    """Holds runtime configuration loaded from environment variables."""

    github_token: str = ""
    github_models_base_url: str = "https://models.github.ai/inference"
    model_name: str = "openai/gpt-4.1"
    embedding_model: str = "openai/text-embedding-3-small"

    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 5

    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection_name: str = "knowledgeflow"
    qdrant_vector_size: int = 1536

    docs_dir: str = "./docs"

    confidence_threshold: float = 0.75
    max_retries: int = 2

    database_url: str = "sqlite:///./knowledgeflow.db"
    cache_ttl: int = 300

    langsmith_api_key: str = ""
    langsmith_project: str = "knowledgeflow"
    metrics_port: int = 8001
    log_level: str = "INFO"
    redis_url: str = ""
    session_ttl_seconds: int = 3600
    chat_history_window: int = 10
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    api_rate_limit_cooldown_seconds: int = 60
    api_rate_limit_max_attempts: int = 3


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value in (None, "") else value


def load_config() -> Config:
    """Loads configuration from the process environment and optional .env file."""

    load_dotenv()
    return Config(
        github_token=_env("GITHUB_TOKEN", ""),
        github_models_base_url=_env("GITHUB_MODELS_BASE_URL", "https://models.github.ai/inference"),
        model_name=_env("MODEL_NAME", "openai/gpt-4.1"),
        embedding_model=_env("EMBEDDING_MODEL", "openai/text-embedding-3-small"),
        chunk_size=int(_env("CHUNK_SIZE", "500")),
        chunk_overlap=int(_env("CHUNK_OVERLAP", "50")),
        top_k=int(_env("TOP_K", "5")),
        qdrant_url=_env("QDRANT_URL", ""),
        qdrant_api_key=_env("QDRANT_API_KEY", ""),
        qdrant_collection_name=_env("QDRANT_COLLECTION_NAME", "knowledgeflow"),
        qdrant_vector_size=int(_env("QDRANT_VECTOR_SIZE", "1536")),
        docs_dir=_env("DOCS_DIR", "./docs"),
        confidence_threshold=float(_env("CONFIDENCE_THRESHOLD", "0.75")),
        max_retries=int(_env("MAX_RETRIES", "2")),
        database_url=_env("DATABASE_URL", "sqlite:///./knowledgeflow.db"),
        cache_ttl=int(_env("CACHE_TTL", "300")),
        langsmith_api_key=_env("LANGSMITH_API_KEY", ""),
        langsmith_project=_env("LANGSMITH_PROJECT", "knowledgeflow"),
        metrics_port=int(_env("METRICS_PORT", "8001")),
        log_level=_env("LOG_LEVEL", "INFO"),
        redis_url=_env("REDIS_URL", ""),
        session_ttl_seconds=int(_env("SESSION_TTL_SECONDS", "3600")),
        chat_history_window=int(_env("CHAT_HISTORY_WINDOW", "10")),
        api_host=_env("API_HOST", "0.0.0.0"),
        api_port=int(_env("API_PORT", "8000")),
        api_rate_limit_cooldown_seconds=int(_env("API_RATE_LIMIT_COOLDOWN_SECONDS", "60")),
        api_rate_limit_max_attempts=int(_env("API_RATE_LIMIT_MAX_ATTEMPTS", "3")),
    )
