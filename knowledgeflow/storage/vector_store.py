"""Persistent local Chroma vector store wrapper."""

from __future__ import annotations

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from knowledgeflow.config import Config
from knowledgeflow.ingestion.embedder import EmbedderService
from knowledgeflow.observability.logging_config import get_logger
from knowledgeflow.observability.metrics import CHUNKS_IN_STORE

logger = get_logger(__name__)


class VectorStore:
    """Wrap Chroma operations behind a small project-specific API."""

    def __init__(self, config: Config, embedder: EmbedderService) -> None:
        """Initialise a persistent Chroma collection."""

        self.config = config
        self.embedding_function = embedder.get_embeddings()
        self.store = Chroma(
            persist_directory=config.chroma_persist_dir,
            embedding_function=self.embedding_function,
        )
        logger.info("vector_store_initialised", path=config.chroma_persist_dir)

    def is_empty(self) -> bool:
        """Return True when the Chroma collection has no vectors."""

        return self.store._collection.count() == 0

    def add_documents(self, chunks: list[Document]) -> None:
        """Embed and add chunks in batches of 100 with a progress bar."""

        batch_size = 100
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
        ) as progress:
            task = progress.add_task("Embedding chunks", total=len(chunks))
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                self.store.add_documents(batch)
                progress.update(task, advance=len(batch))

        total = self.store._collection.count()
        CHUNKS_IN_STORE.set(total)
        logger.info("documents_added_to_vector_store", chunks_added=len(chunks), total_in_store=total)

    def similarity_search(self, query: str, k: int) -> list[Document]:
        """Return the top-k most similar chunks for a query."""

        return self.store.similarity_search(query, k=k)

    def clear(self) -> None:
        """Delete and recreate the Chroma collection."""

        self.store.delete_collection()
        self.store = Chroma(
            persist_directory=self.config.chroma_persist_dir,
            embedding_function=self.embedding_function,
        )
        CHUNKS_IN_STORE.set(0)
        logger.info("vector_store_cleared", path=self.config.chroma_persist_dir)
