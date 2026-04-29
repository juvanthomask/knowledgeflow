"""Retriever that adds caching and context formatting around Chroma."""

from __future__ import annotations

from langchain_core.documents import Document

from knowledgeflow.config import Config
from knowledgeflow.observability.logging_config import get_logger
from knowledgeflow.observability.metrics import CACHE_HIT_RATIO
from knowledgeflow.storage.cache import InMemoryCache
from knowledgeflow.storage.vector_store import VectorStore

logger = get_logger(__name__)


class Retriever:
    """Retrieve relevant chunks and format them for the answer prompt."""

    def __init__(self, vector_store: VectorStore, cache: InMemoryCache, config: Config) -> None:
        """Store vector store, cache, and retrieval settings."""

        self.vector_store = vector_store
        self.cache = cache
        self.config = config
        self.last_cache_hit = False

    def retrieve(self, query: str) -> list[Document]:
        """Retrieve chunks for a query, using the cache before Chroma."""

        cached = self.cache.get(query)
        if cached is not None:
            self.last_cache_hit = True
            CACHE_HIT_RATIO.set(self.cache.hit_ratio())
            logger.info("chunks_retrieved", chunks_retrieved=len(cached), cache_hit=True, query=query)
            return cached

        self.last_cache_hit = False
        docs = self.vector_store.similarity_search(query, self.config.top_k)
        self.cache.set(query, docs)
        CACHE_HIT_RATIO.set(self.cache.hit_ratio())
        logger.info("chunks_retrieved", chunks_retrieved=len(docs), cache_hit=False, query=query)
        return docs

    def format_context(self, docs: list[Document]) -> str:
        """Format retrieved chunks into source-labelled context for the LLM."""

        # Formatting matters - clear source labels help the LLM
        # attribute claims correctly and reduce hallucination.
        blocks: list[str] = []
        for doc in docs:
            metadata = doc.metadata
            source = metadata.get("source", "unknown")
            chunk_index = metadata.get("chunk_index", "?")
            char_count = metadata.get("char_count", len(doc.page_content))
            blocks.append(
                f"[Source: {source} | Chunk {chunk_index} | {char_count} chars]\n"
                f"{doc.page_content}"
            )
        return "\n\n".join(blocks)

    def build_sources(self, docs: list[Document]) -> list[dict[str, int | str]]:
        """Extract source metadata for display and database storage."""

        sources: list[dict[str, int | str]] = []
        for doc in docs:
            metadata = doc.metadata
            sources.append(
                {
                    "source": str(metadata.get("source", "unknown")),
                    "chunk_index": int(metadata.get("chunk_index", -1)),
                    "char_count": int(metadata.get("char_count", len(doc.page_content))),
                }
            )
        return sources
