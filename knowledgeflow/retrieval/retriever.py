from __future__ import annotations

from knowledgeflow.observability.logging_config import get_logger


logger = get_logger(__name__)


class Retriever:
    def __init__(self, config, vector_store, cache=None):
        self.config = config
        self.vector_store = vector_store
        self.cache = cache

    def retrieve(self, query: str):
        cache_key = f"retrieval:{query}:{self.config.top_k}"
        if self.cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

        chunks = self.vector_store.similarity_search(query, k=self.config.top_k)
        context = "\n\n".join(chunk.page_content for chunk in chunks)
        sources = []
        seen = set()
        for chunk in chunks:
            source = chunk.metadata.get("source", "unknown")
            if source not in seen:
                seen.add(source)
                sources.append(source)

        result = (chunks, context, sources)
        if self.cache:
            self.cache.set(cache_key, result)
        logger.info("retrieval_completed", query=query, chunks=len(chunks))
        return result

