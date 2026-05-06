from __future__ import annotations

from langchain_core.documents import Document


class ChunkSplitter:
    def __init__(self, config):
        self.config = config

    def split_documents(self, documents: list[Document]) -> list[Document]:
        chunks: list[Document] = []
        chunk_size = max(1, int(self.config.chunk_size))
        overlap = max(0, min(int(self.config.chunk_overlap), chunk_size - 1))
        step = chunk_size - overlap

        for document in documents:
            text = document.page_content
            source = document.metadata.get("source", "unknown")
            index = 0
            start = 0
            while start < len(text):
                end = min(len(text), start + chunk_size)
                chunk_text = text[start:end].strip()
                if chunk_text:
                    chunks.append(
                        Document(
                            page_content=chunk_text,
                            metadata={
                                **document.metadata,
                                "source": source,
                                "parent_index": document.metadata.get("parent_index"),
                                "chunk_index": index,
                                "start": start,
                                "end": end,
                            },
                        )
                    )
                index += 1
                start += step
        return chunks
