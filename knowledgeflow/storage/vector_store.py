"""Vector store wrapper with Chroma and Qdrant backends."""

from __future__ import annotations

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import Distance, VectorParams
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from knowledgeflow.config import Config
from knowledgeflow.ingestion.embedder import EmbedderService
from knowledgeflow.observability.logging_config import get_logger
from knowledgeflow.observability.metrics import CHUNKS_IN_STORE
from knowledgeflow.utils.rate_limit import run_with_rate_limit_backoff

logger = get_logger(__name__)


class VectorStore:
    """Wrap Chroma or Qdrant operations behind one project-specific API."""

    def __init__(self, config: Config, embedder: EmbedderService) -> None:
        """Initialise the configured vector-store backend."""

        self.config = config
        self.embedding_function = embedder.get_embeddings()
        self.backend = config.vector_store_backend
        self.qdrant_client: QdrantClient | None = None

        if self.backend == "chroma":
            self.store = Chroma(
                persist_directory=config.chroma_persist_dir,
                embedding_function=self.embedding_function,
            )
            logger.info("vector_store_initialised", backend="chroma", path=config.chroma_persist_dir)
        elif self.backend == "qdrant":
            self.store = self._initialise_qdrant()
            logger.info(
                "vector_store_initialised",
                backend="qdrant",
                collection=config.qdrant_collection_name,
                url=config.qdrant_url,
            )
        else:
            raise ValueError("VECTOR_STORE must be either 'chroma' or 'qdrant'.")

    def _initialise_qdrant(self) -> QdrantVectorStore:
        """Create a Qdrant client and collection-backed vector store."""

        if not self.config.qdrant_url:
            raise ValueError("QDRANT_URL is required when VECTOR_STORE=qdrant.")

        self.qdrant_client = QdrantClient(
            url=self.config.qdrant_url,
            api_key=self.config.qdrant_api_key or None,
        )
        if not self.qdrant_client.collection_exists(self.config.qdrant_collection_name):
            self.qdrant_client.create_collection(
                collection_name=self.config.qdrant_collection_name,
                vectors_config=VectorParams(
                    size=self.config.qdrant_vector_size,
                    distance=Distance.COSINE,
                ),
            )
            logger.info(
                "qdrant_collection_created",
                collection=self.config.qdrant_collection_name,
                vector_size=self.config.qdrant_vector_size,
            )
        return QdrantVectorStore(
            client=self.qdrant_client,
            collection_name=self.config.qdrant_collection_name,
            embedding=self.embedding_function,
        )

    def is_empty(self) -> bool:
        """Return True when the configured vector store has no vectors."""

        return self._count_vectors() == 0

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
                run_with_rate_limit_backoff(
                    lambda batch=batch: self.store.add_documents(batch),
                    label="vector_store_add_documents",
                    min_delay_seconds=self.config.api_rate_limit_cooldown_seconds,
                    max_attempts=self.config.api_rate_limit_max_attempts,
                )
                progress.update(task, advance=len(batch))

        total = self._count_vectors()
        CHUNKS_IN_STORE.set(total)
        logger.info(
            "documents_added_to_vector_store",
            backend=self.backend,
            chunks_added=len(chunks),
            total_in_store=total,
        )

    def similarity_search(self, query: str, k: int) -> list[Document]:
        """Return the top-k most similar chunks for a query."""

        return run_with_rate_limit_backoff(
            lambda: self.store.similarity_search(query, k=k),
            label="vector_store_similarity_search",
            min_delay_seconds=self.config.api_rate_limit_cooldown_seconds,
            max_attempts=self.config.api_rate_limit_max_attempts,
        )

    def clear(self) -> None:
        """Delete and recreate the configured vector collection."""

        if self.backend == "chroma":
            self.store.delete_collection()
            self.store = Chroma(
                persist_directory=self.config.chroma_persist_dir,
                embedding_function=self.embedding_function,
            )
        elif self.backend == "qdrant":
            if self.qdrant_client is None:
                raise RuntimeError("Qdrant client is not initialised.")
            try:
                self.qdrant_client.delete_collection(self.config.qdrant_collection_name)
            except UnexpectedResponse:
                logger.warning("qdrant_collection_delete_skipped", collection=self.config.qdrant_collection_name)
            self.store = self._initialise_qdrant()
        CHUNKS_IN_STORE.set(0)
        logger.info("vector_store_cleared", backend=self.backend)

    def _count_vectors(self) -> int:
        """Return vector count for the active backend."""

        if self.backend == "chroma":
            return int(self.store._collection.count())
        if self.qdrant_client is None:
            raise RuntimeError("Qdrant client is not initialised.")
        count_result = self.qdrant_client.count(
            collection_name=self.config.qdrant_collection_name,
            exact=True,
        )
        return int(count_result.count)
