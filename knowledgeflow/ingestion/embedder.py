"""Embedding model service for Chroma."""

from __future__ import annotations

from langchain_openai import OpenAIEmbeddings

from knowledgeflow.config import Config


class EmbedderService:
    """Own the OpenAI-compatible embedding client configured for GitHub Models."""

    def __init__(self, config: Config) -> None:
        """Initialise embeddings using values that flow from .env through Config."""

        self.config = config
        # Embedding converts text into a list of ~1536 floats
        # that encode semantic meaning. Two chunks about the same topic
        # will have vectors pointing in similar directions - that's what
        # makes similarity search work.
        self.embeddings = OpenAIEmbeddings(
            model=config.embedding_model,
            api_key=config.github_token,
            base_url=config.github_models_base_url,
            max_retries=0,
            retry_min_seconds=config.api_rate_limit_cooldown_seconds,
            retry_max_seconds=config.api_rate_limit_cooldown_seconds,
        )

    def get_embeddings(self) -> OpenAIEmbeddings:
        """Return the configured embeddings client for vector-store use."""

        return self.embeddings
