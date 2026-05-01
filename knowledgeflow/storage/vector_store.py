from __future__ import annotations

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from langchain_qdrant.fastembed_sparse import FastEmbedSparse
from qdrant_client import QdrantClient
from qdrant_client.http import models
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from knowledgeflow.observability.logging_config import get_logger
from knowledgeflow.observability.metrics import CHUNKS_IN_STORE
from knowledgeflow.utils.rate_limit import run_with_rate_limit_backoff


logger = get_logger(__name__)


class VectorStore:
    def __init__(self, config, embedder):
        self.config = config
        self.embedder = embedder
        self.client = QdrantClient(url=config.qdrant_url, api_key=config.qdrant_api_key)
        self.sparse_embedder = FastEmbedSparse(model_name="Qdrant/bm25")
        self._ensure_hybrid_collection()
        self.store = QdrantVectorStore(
            client=self.client,
            collection_name=config.qdrant_collection_name,
            embedding=embedder,
            retrieval_mode=RetrievalMode.HYBRID,
            sparse_embedding=self.sparse_embedder,
            validate_collection_config=False,
        )
        logger.info("vector_store_initialised", collection=config.qdrant_collection_name)

    def _create_collection(self) -> None:
        self.client.create_collection(
            collection_name=self.config.qdrant_collection_name,
            vectors_config=models.VectorParams(
                size=self.config.qdrant_vector_size,
                distance=models.Distance.COSINE,
            ),
            sparse_vectors_config={
                "langchain-sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF
                )
            },
        )

    def _collection_matches_hybrid_config(self) -> bool:
        if not self.client.collection_exists(self.config.qdrant_collection_name):
            return False

        collection_info = self.client.get_collection(collection_name=self.config.qdrant_collection_name)
        params = collection_info.config.params

        dense_vectors = params.vectors
        if isinstance(dense_vectors, dict):
            if "" not in dense_vectors:
                return False
            dense_vectors = dense_vectors[""]

        if dense_vectors.size != self.config.qdrant_vector_size:
            return False

        if dense_vectors.distance != models.Distance.COSINE:
            return False

        sparse_vectors = params.sparse_vectors or {}
        return "langchain-sparse" in sparse_vectors

    def _ensure_hybrid_collection(self) -> None:
        if self._collection_matches_hybrid_config():
            return

        if self.client.collection_exists(self.config.qdrant_collection_name):
            logger.warning(
                "recreating_hybrid_collection",
                collection=self.config.qdrant_collection_name,
            )
            self.client.delete_collection(collection_name=self.config.qdrant_collection_name)

        self._create_collection()

    def is_empty(self) -> bool:
        count = self.client.count(
            collection_name=self.config.qdrant_collection_name,
            exact=True,
        ).count
        return count == 0

    def add_documents(self, chunks: list[Document]):
        if not chunks:
            return

        batch_size = 100
        batches = [chunks[index : index + batch_size] for index in range(0, len(chunks), batch_size)]
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
        ) as progress:
            task = progress.add_task("Adding documents", total=len(chunks))
            for batch in batches:
                def _call():
                    return self.store.add_documents(batch)

                run_with_rate_limit_backoff(
                    _call,
                    max_attempts=self.config.api_rate_limit_max_attempts,
                    cooldown_seconds=self.config.api_rate_limit_cooldown_seconds,
                )
                progress.update(task, advance=len(batch))

        CHUNKS_IN_STORE.set(self.client.count(
            collection_name=self.config.qdrant_collection_name,
            exact=True,
        ).count)
        logger.info("documents_added_to_vector_store", count=len(chunks))

    def similarity_search(self, query: str, k: int) -> list[Document]:
        def _call():
            return self.store.similarity_search(
                query,
                k=k,
                hybrid_fusion=models.FusionQuery(fusion=models.Fusion.RRF),
            )

        return run_with_rate_limit_backoff(
            _call,
            max_attempts=self.config.api_rate_limit_max_attempts,
            cooldown_seconds=self.config.api_rate_limit_cooldown_seconds,
        )

    def clear(self) -> None:
        if self.client.collection_exists(self.config.qdrant_collection_name):
            self.client.delete_collection(collection_name=self.config.qdrant_collection_name)
        self._create_collection()
        CHUNKS_IN_STORE.set(0)
