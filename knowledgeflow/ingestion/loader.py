from __future__ import annotations

from pathlib import Path

import pdfplumber
from langchain_core.documents import Document

from knowledgeflow.observability.logging_config import get_logger


logger = get_logger(__name__)


class DocumentLoader:
    def __init__(self, config):
        self.config = config

    def load_documents(self) -> list[Document]:
        docs_dir = Path(self.config.docs_dir)
        if not docs_dir.exists():
            logger.warning("docs_dir_missing", docs_dir=str(docs_dir))
            return []

        documents: list[Document] = []
        parent_index = 0
        for path in sorted(docs_dir.rglob("*")):
            if path.is_dir():
                continue
            suffix = path.suffix.lower()
            if suffix not in {".md", ".txt", ".pdf"}:
                continue
            text = self._read_file(path)
            if not text.strip():
                continue
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(path),
                        "parent_index": parent_index,
                    },
                )
            )
            parent_index += 1
        logger.info("documents_loaded", count=len(documents))
        return documents

    def _read_file(self, path: Path) -> str:
        if path.suffix.lower() == ".pdf":
            pieces: list[str] = []
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    pieces.append(page.extract_text() or "")
            return "\n".join(pieces)
        return path.read_text(encoding="utf-8", errors="ignore")
