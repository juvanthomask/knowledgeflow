"""KnowledgeFlow command-line interface."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.pretty import pprint
from sqlalchemy.orm import Session

from knowledgeflow.agent.graph import build_graph
from knowledgeflow.agent.state import AgentState
from knowledgeflow.config import Config, load_config
from knowledgeflow.evaluation.golden import load_golden_dataset
from knowledgeflow.evaluation.ragas_runner import (
    persist_eval_result,
    render_eval_summary,
    run_agent_for_examples,
    run_ragas_evaluation,
)
from knowledgeflow.ingestion.embedder import EmbedderService
from knowledgeflow.ingestion.loader import DocumentLoader
from knowledgeflow.ingestion.splitter import ChunkSplitter
from knowledgeflow.observability.logging_config import get_logger, setup_logging
from knowledgeflow.observability.metrics import QUERIES_TOTAL, QUERY_LATENCY_SECONDS, start_metrics_server
from knowledgeflow.observability.tracing import setup_langsmith
from knowledgeflow.retrieval.retriever import Retriever
from knowledgeflow.storage.cache import InMemoryCache
from knowledgeflow.storage.database import init_db, log_query
from knowledgeflow.storage.vector_store import VectorStore

console = Console()
logger = get_logger(__name__)


def init_observability(config: Config) -> None:
    """Initialise structured logs, metrics, and optional LangSmith tracing."""

    setup_logging(config.log_level)
    start_metrics_server(config.metrics_port)
    tracing_enabled = setup_langsmith(config.langsmith_api_key, config.langsmith_project)
    logger.info("observability_initialised", metrics_port=config.metrics_port, tracing_enabled=tracing_enabled)


def build_vector_store(config: Config) -> VectorStore:
    """Construct the embedder and vector store for ingest or query commands."""

    embedder = EmbedderService(config)
    return VectorStore(config, embedder)


def ingest_command(config: Config) -> None:
    """Load, split, embed, and persist local documents."""

    loader = DocumentLoader(config)
    splitter = ChunkSplitter(config)
    vector_store = build_vector_store(config)

    docs = loader.load_directory(Path(config.docs_dir))
    chunks = splitter.split(docs)
    vector_store.add_documents(chunks)

    logger.info("ingest_completed", docs_loaded=len(docs), chunks_stored=len(chunks))
    console.print(
        f"[green]Ingest complete[/green] · Loaded {len(docs)} docs · "
        f"Split into {len(chunks)} chunks · Stored {len(chunks)} vectors"
    )


def query_command(config: Config, question: str, debug: bool) -> None:
    """Run a user query through the RAG LangGraph agent."""

    start = time.perf_counter()
    vector_store = build_vector_store(config)
    if vector_store.is_empty():
        console.print("[red]Vector store is empty.[/red] Run: python main.py ingest")
        logger.warning("query_rejected_empty_vector_store")
        return

    cache = InMemoryCache(config.cache_ttl)
    retriever = Retriever(vector_store, cache, config)
    agent = build_graph(config, retriever, cache)

    initial_state: AgentState = {
        "query": question,
        "original_query": question,
        "query_type": "",
        "retrieved_chunks": [],
        "context": "",
        "answer": "",
        "confidence_score": 0.0,
        "critique_reasoning": "",
        "retry_count": 0,
        "sources": [],
        "final_answer": "",
        "latency_ms": 0.0,
    }

    final_state = agent.invoke(initial_state)
    latency_ms = (time.perf_counter() - start) * 1000
    final_state["latency_ms"] = latency_ms

    QUERY_LATENCY_SECONDS.observe(latency_ms / 1000)
    QUERIES_TOTAL.labels(query_type=final_state["query_type"], status="success").inc()

    engine = init_db(config.database_url)
    with Session(engine) as session:
        log_query(session, final_state, latency_ms)

    render_answer(final_state, latency_ms)

    if debug:
        console.rule("[bold]Debug: Agent State[/bold]")
        pprint(final_state)
        console.rule("[bold]Debug: Context Sent to LLM[/bold]")
        console.print(final_state["context"])


def evaluate_command(config: Config, dataset_path: Path, output_path: Path) -> None:
    """Run the golden dataset through KnowledgeFlow and score it with RAGAS."""

    vector_store = build_vector_store(config)
    if vector_store.is_empty():
        console.print("[red]Vector store is empty.[/red] Run: python main.py ingest")
        logger.warning("evaluation_rejected_empty_vector_store")
        return

    engine = init_db(config.database_url)
    examples = load_golden_dataset(dataset_path)
    console.print(f"[cyan]Running {len(examples)} golden examples[/cyan] from {dataset_path}")
    rows = run_agent_for_examples(config, engine, vector_store, examples)
    summary, score_rows = run_ragas_evaluation(config, rows)

    merged_rows = []
    for row, score_row in zip(rows, score_rows, strict=True):
        merged = dict(row)
        merged["ragas_scores"] = {
            key: value
            for key, value in score_row.items()
            if key
            not in {
                "user_input",
                "response",
                "retrieved_contexts",
                "reference",
            }
        }
        merged_rows.append(merged)

    persist_eval_result(engine, summary, merged_rows, output_path)
    render_eval_summary(summary, merged_rows, output_path)


def render_answer(final_state: dict, latency_ms: float) -> None:
    """Render the final answer, metadata, and sources with Rich."""

    console.print(Panel(final_state["final_answer"], title="Answer", border_style="cyan"))
    confidence = final_state["confidence_score"]
    confidence_mark = "OK" if confidence >= 0.75 else "LOW"
    console.print(f"Query type:   [cyan]{final_state['query_type']}[/cyan]")
    console.print(f"Confidence:   {confidence:.2f} {confidence_mark}")
    console.print(f"Retries:      {final_state['retry_count']}")
    console.print(f"Latency:      {latency_ms:.0f}ms")
    console.print("\nSources used:")
    for source in final_state["sources"]:
        console.print(
            f"  * {source['source']}   "
            f"(chunk {source['chunk_index']}, {source['char_count']} chars)"
        )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for ingest and query commands."""

    parser = argparse.ArgumentParser(description="KnowledgeFlow local RAG CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("ingest", help="Load documents and populate Chroma")

    query_parser = subparsers.add_parser("query", help="Ask a question over ingested documents")
    query_parser.add_argument("question", help="Question to ask the KnowledgeFlow agent")
    query_parser.add_argument("--debug", action="store_true", help="Show full state and prompt context")

    eval_parser = subparsers.add_parser("evaluate", help="Run RAGAS evals over the golden dataset")
    eval_parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/golden_dataset.json"),
        help="Path to the golden dataset JSON file",
    )
    eval_parser.add_argument(
        "--output",
        type=Path,
        default=Path("evals/results/latest.json"),
        help="Where to write the evaluation result JSON",
    )

    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""

    config = load_config()
    init_observability(config)
    init_db(config.database_url)
    args = parse_args()

    if args.command == "ingest":
        ingest_command(config)
    elif args.command == "query":
        query_command(config, args.question, args.debug)
    elif args.command == "evaluate":
        evaluate_command(config, args.dataset, args.output)


if __name__ == "__main__":
    main()
