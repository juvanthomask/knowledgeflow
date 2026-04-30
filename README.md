# KnowledgeFlow

KnowledgeFlow is a local document Q&A system that combines retrieval augmented generation with LangGraph control flow. It ingests PDF and Markdown documents, stores embeddings in a local Chroma database, answers questions from the command line, retries weak retrieval with a query rewrite, and records logs, metrics, traces, and query history.

No Docker, Redis, PostgreSQL, or external service process is required. The app runs from a Python virtual environment and stores data in local files.

## Architecture Overview

```text
User question
    |
    v
query_router -> retriever -> answer_generator -> self_critique
                   ^                              |
                   |                              | low confidence and retries remain
                   +--------- query_rewriter <----+
                                                  |
                                                  v
                                                 END
```

The graph has five nodes:

| Node | Purpose |
| --- | --- |
| query_router | Classifies the question as factual, summarisation, or multi_hop. |
| retriever | Pulls relevant chunks from Chroma and formats source-labelled context. |
| answer_generator | Produces an answer using only retrieved context. |
| self_critique | Scores whether the answer is faithful to the retrieved context. |
| query_rewriter | Rewrites low-confidence queries and sends them back to retrieval. |

## Prerequisites

- Python 3.11+
- A GitHub personal access token with GitHub Models access
- Optional LangSmith API key for traces

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set `GITHUB_TOKEN`. KnowledgeFlow uses GitHub Models through the OpenAI-compatible API, so the model names must keep the `openai/` prefix.

By default, vectors are stored locally in Chroma:

```env
VECTOR_STORE=chroma
```

To use Qdrant Cloud instead, set:

```env
VECTOR_STORE=qdrant
QDRANT_URL=https://your-cluster-url
QDRANT_API_KEY=your_qdrant_api_key
QDRANT_COLLECTION_NAME=knowledgeflow
QDRANT_VECTOR_SIZE=1536
```

After switching vector stores, run ingestion again so the selected backend has document chunks.

## Usage

Ingest the sample documents:

```bash
python main.py ingest
```

Ask a question:

```bash
python main.py query "What was Arclight's Q3 revenue?"
```

Launch the browser UI:

```bash
streamlit run streamlit_app.py
```

Show the full graph state and retrieved context:

```bash
python main.py query "What was Q3 revenue?" --debug
```

Run the golden dataset through RAGAS evaluation:

```bash
python main.py evaluate
```

This reads `evals/golden_dataset.json`, runs each question through the same LangGraph agent, scores the results with RAGAS, writes `evals/results/latest.json`, and stores a compact eval run in SQLite.

Try these examples after ingestion:

```bash
python main.py query "Summarise the IT security policy"
python main.py query "How do CloudSync pricing and Arclight revenue relate?"
python main.py query "Who is the prime minister of India?"
```

## What Each File Does

| File | Purpose |
| --- | --- |
| `main.py` | CLI entrypoint for `ingest` and `query`. |
| `streamlit_app.py` | Browser UI for ingestion, chat, sources, and debug context. |
| `evals/golden_dataset.json` | Curated reference questions and answers for repeatable RAGAS evaluation. |
| `knowledgeflow/config.py` | Loads `.env` into a simple dataclass. |
| `knowledgeflow/ingestion/loader.py` | Loads Markdown and PDF files into documents. |
| `knowledgeflow/ingestion/splitter.py` | Splits documents into overlapping chunks. |
| `knowledgeflow/ingestion/embedder.py` | Creates the GitHub Models embedding client. |
| `knowledgeflow/storage/vector_store.py` | Wraps Chroma or Qdrant vector-store operations. |
| `knowledgeflow/storage/database.py` | Defines SQLite query history and eval tables. |
| `knowledgeflow/storage/cache.py` | Provides a local TTL cache with hit ratio tracking. |
| `knowledgeflow/retrieval/retriever.py` | Retrieves chunks, caches results, and formats context. |
| `knowledgeflow/agent/state.py` | Defines the LangGraph state shape. |
| `knowledgeflow/agent/prompts.py` | Contains every LLM prompt template. |
| `knowledgeflow/agent/nodes.py` | Implements the five graph nodes as testable functions. |
| `knowledgeflow/agent/graph.py` | Builds the graph and writes the Mermaid diagram. |
| `knowledgeflow/observability/logging_config.py` | Configures JSON logs with structlog. |
| `knowledgeflow/observability/metrics.py` | Defines and starts Prometheus metrics. |
| `knowledgeflow/observability/tracing.py` | Enables LangSmith and node latency tracing. |
| `docs/*.md` | Sample corpus and generated graph diagram. |

## Observability

Metrics start automatically on `localhost:8001` for every command:

```bash
curl http://localhost:8001/metrics | grep knowledgeflow
```

The app exposes query totals, retries, LLM calls, token counts, query latency, node latency, retrieval chunk counts, latest confidence score, Chroma vector count, and cache hit ratio.

LangSmith tracing is optional. Set these values in `.env`:

```bash
LANGSMITH_API_KEY=your_key
LANGSMITH_PROJECT=knowledgeflow
```

When enabled, LangChain and LangGraph calls appear in LangSmith as trace trees with node inputs, outputs, timing, and model calls.

## Key Concepts

Chunking splits long documents into smaller overlapping pieces. Smaller pieces make retrieval more precise, while overlap helps preserve facts that sit near a boundary.

Embeddings convert text into numeric vectors that encode meaning. Similar ideas land near each other in vector space, even when the wording differs.

Vector search compares the query vector to stored chunk vectors and returns the closest matches. Chroma stores those vectors locally in `./chroma_db`; Qdrant stores them in your configured Qdrant collection.

LangGraph state is the shared typed dictionary passed between nodes. Each node reads the keys it needs and returns only the keys it changes.

Self-critique asks a second model call to judge whether the generated answer is grounded in the retrieved context. Low scores trigger a query rewrite and another retrieval attempt.

RAGAS evaluation runs a fixed golden dataset through the whole RAG pipeline and scores answer faithfulness, answer relevancy, context precision, context recall, and answer correctness. The golden dataset matters because it gives you the same questions every run, so changes to chunking, retrieval, prompts, or vector stores can be compared honestly.

## Tuning Guide

`CHUNK_SIZE` controls how much text goes into each chunk. Lower values improve precision but create more chunks. Higher values provide broader context but can blur relevance.

`TOP_K` controls how many chunks retrieval returns. Increase it for summaries or cross-document questions. Decrease it for focused factual questions where too much context distracts the model.

`CONFIDENCE_THRESHOLD` controls retry sensitivity. A lower threshold returns answers faster with fewer rewrites. A higher threshold is stricter and can improve grounding at the cost of latency and tokens.

`API_RATE_LIMIT_COOLDOWN_SECONDS` controls the minimum wait after a `429 Too Many Requests` response before the app retries. The default is `60`, which is long enough to avoid the fast retry loop that usually trips GitHub Models rate limits.

`API_RATE_LIMIT_MAX_ATTEMPTS` caps how many times the app will retry a rate-limited model call before failing.

## What Comes Next

Phase 3 can add hybrid retrieval and a FastAPI interface. Hybrid retrieval would combine vector search with keyword scoring, which helps exact product names, dates, and policy terms. FastAPI would turn the CLI workflow into a local HTTP app while keeping the same Chroma, SQLite, cache, metrics, and LangGraph core.
