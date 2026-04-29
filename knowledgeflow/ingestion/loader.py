"""Document loading utilities for Markdown and PDF files."""

from __future__ import annotations

from pathlib import Path

import pdfplumber
from langchain_core.documents import Document
from rich.console import Console

from knowledgeflow.config import Config
from knowledgeflow.observability.logging_config import get_logger

console = Console()
logger = get_logger(__name__)


class DocumentLoader:
    """Load supported document files into LangChain Document objects."""

    def __init__(self, config: Config) -> None:
        """Store configuration for directory defaults and logging context."""

        self.config = config

    def load_markdown(self, path: Path) -> list[Document]:
        """Read a Markdown file and return a single Document."""

        text = path.read_text(encoding="utf-8")
        metadata = {"source": path.name, "type": "markdown", "file_path": str(path)}
        return [Document(page_content=text, metadata=metadata)]

    def load_pdf(self, path: Path) -> list[Document]:
        """Read a PDF file and return one Document per non-empty page."""

        documents: list[Document] = []
        with pdfplumber.open(path) as pdf:
            for page_index, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                if not text.strip():
                    continue
                metadata = {
                    "source": path.name,
                    "page": page_index,
                    "type": "pdf",
                    "file_path": str(path),
                }
                documents.append(Document(page_content=text, metadata=metadata))
        return documents

    def load_directory(self, dir_path: Path) -> list[Document]:
        """Walk a directory and load all supported document files."""

        all_documents: list[Document] = []
        loaded_files = 0
        supported_extensions = {".md", ".markdown", ".pdf"}

        if not dir_path.exists():
            logger.warning("docs_dir_missing", path=str(dir_path))
            console.print(f"[red]Document directory not found:[/red] {dir_path}")
            return []

        for path in sorted(dir_path.rglob("*")):
            if not path.is_file():
                continue
            suffix = path.suffix.lower()
            if suffix not in supported_extensions:
                logger.warning("unsupported_file_skipped", path=str(path), suffix=suffix)
                continue
            if suffix in {".md", ".markdown"}:
                documents = self.load_markdown(path)
            else:
                documents = self.load_pdf(path)
            all_documents.extend(documents)
            loaded_files += 1

        console.print(
            f"[green]Loaded {loaded_files} files[/green] · "
            f"[cyan]{len(all_documents)} pages/docs[/cyan]"
        )
        logger.info("documents_loaded", files_loaded=loaded_files, total_docs=len(all_documents))
        return all_documents
