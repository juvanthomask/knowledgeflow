# KnowledgeFlow

KnowledgeFlow is a CLI RAG system built around LangGraph, Qdrant Cloud, GitHub Models, RAGAS, LangSmith, SQLite, Prometheus, Structlog, and Rich.

## Commands

```bash
python main.py ingest
python main.py query "What is ..."
python main.py evaluate --dataset evals/golden_dataset.json --output output/eval_results.json
```

## Setup

1. Copy `.env.example` to `.env`.
2. Fill in GitHub Models, Qdrant, and LangSmith credentials.
3. Install dependencies with `pip install -r requirements.txt`.

## Notes

- Qdrant is the only vector store backend.
- LangSmith feedback is pushed for RAGAS metrics when `LANGSMITH_API_KEY` is set.
- The graph writes a Mermaid diagram to `docs/agent_graph.md` when built.
