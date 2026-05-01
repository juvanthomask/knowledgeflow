from __future__ import annotations

from langchain_openai import OpenAIEmbeddings


def build_embedder(config) -> OpenAIEmbeddings:
    kwargs = {
        "model": config.embedding_model,
        "api_key": config.github_token,
        "base_url": config.github_models_base_url,
        "max_retries": 0,
    }
    if "text-embedding-3" in config.embedding_model:
        kwargs["dimensions"] = config.qdrant_vector_size
    return OpenAIEmbeddings(**kwargs)

