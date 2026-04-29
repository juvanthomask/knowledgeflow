"""Chunk documents before embedding."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from knowledgeflow.config import Config
from knowledgeflow.observability.logging_config import get_logger

logger = get_logger(__name__)


class ChunkSplitter:
    """Split source documents into semantically useful chunks."""

    def __init__(self, config: Config) -> None:
        """Create the configured recursive text splitter."""

        self.config = config
        # It tries to split on paragraph breaks first, then newlines,
        # then sentences - preserving semantic units. A plain
        # CharacterTextSplitter splits blindly on character count,
        # often cutting sentences mid-way.
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def split(self, documents: list[Document]) -> list[Document]:
        """Split documents and annotate each chunk with stable metadata."""

        chunks: list[Document] = []
        for document in documents:
            split_texts = self.splitter.split_text(document.page_content)
            for chunk_index, text in enumerate(split_texts):
                metadata = dict(document.metadata)
                metadata["chunk_index"] = chunk_index
                metadata["char_count"] = len(text)
                chunks.append(Document(page_content=text, metadata=metadata))

        sizes = [len(chunk.page_content) for chunk in chunks]
        avg_size = sum(sizes) / len(sizes) if sizes else 0
        logger.info(
            "documents_split",
            total_chunks=len(chunks),
            avg_chunk_size=avg_size,
            min_chunk_size=min(sizes) if sizes else 0,
            max_chunk_size=max(sizes) if sizes else 0,
        )
        return chunks
