# KnowledgeFlow Overview

KnowledgeFlow is a CLI-first RAG application.

It uses LangGraph for orchestration, Qdrant Cloud for vector storage, GitHub Models for LLM and embedding calls, RAGAS for evaluation, LangSmith for tracing and feedback, Prometheus for metrics, SQLite for query and evaluation logging, Structlog for structured logs, and Rich for terminal output.

The retrieval flow is:

1. Load documents from `docs/`.
2. Split them into overlapping chunks.
3. Embed the chunks with the configured GitHub Models embedding endpoint.
4. Store the vectors in Qdrant.
5. Retrieve the top-k chunks for a query.
6. Generate an answer from retrieved context.
7. Self-critique the answer and retry when confidence is too low.

