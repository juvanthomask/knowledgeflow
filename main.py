from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from rich.console import Console
from rich.panel import Panel

from knowledgeflow.agent.graph import build_graph, initial_state
from knowledgeflow.config import Config, load_config
from knowledgeflow.evaluation.golden import load_examples
from knowledgeflow.evaluation.ragas_runner import (
    persist_eval_result,
    push_ragas_feedback_to_langsmith,
    render_eval_summary,
    run_agent_for_examples,
    run_ragas_evaluation,
    test_feedback_for_run,
)
from knowledgeflow.ingestion.embedder import build_embedder
from knowledgeflow.ingestion.loader import DocumentLoader
from knowledgeflow.ingestion.splitter import ChunkSplitter
from knowledgeflow.observability.logging_config import setup_logging
from knowledgeflow.observability.metrics import start_metrics_server
from knowledgeflow.observability.tracing import setup_langsmith
from knowledgeflow.retrieval.retriever import Retriever
from knowledgeflow.storage.cache import TTLCache
from knowledgeflow.storage.database import get_engine, init_db, log_query
from knowledgeflow.storage.vector_store import VectorStore


console = Console()


def _chunk_output(chunk) -> str:
    metadata = getattr(chunk, "metadata", {}) or {}
    source = metadata.get("source", "unknown")
    parent_index = metadata.get("parent_index", "unknown")
    chunk_index = metadata.get("chunk_index", "unknown")
    return f"{source} (parent_index={parent_index}, chunk_index={chunk_index})"


def init_observability(config: Config) -> None:
    setup_logging(config.log_level)
    start_metrics_server(config.metrics_port)
    setup_langsmith(config.langsmith_api_key, config.langsmith_project)


def ingest_command(config: Config) -> None:
    embedder = build_embedder(config)
    vector_store = VectorStore(config, embedder)
    loader = DocumentLoader(config)
    splitter = ChunkSplitter(config)

    documents = loader.load_documents()
    chunks = splitter.split_documents(documents)
    vector_store.add_documents(chunks)

    console.print(f"[green]Ingested {len(chunks)} chunks into Qdrant.[/green]")


def query_command(config: Config, question: str, debug: bool = False) -> None:
    engine = get_engine(config.database_url)
    init_db(engine)

    embedder = build_embedder(config)
    vector_store = VectorStore(config, embedder)
    cache = TTLCache(ttl_seconds=config.cache_ttl)
    retriever = Retriever(config, vector_store, cache)
    graph = build_graph(config, retriever, cache)

    run_id = uuid4()
    started = perf_counter()
    final_state = graph.invoke(initial_state(question), config={"run_id": run_id})
    latency_ms = (perf_counter() - started) * 1000.0

    log_query(
        engine,
        run_id=str(run_id),
        question=question,
        answer=final_state.get("final_answer", ""),
        query_type=final_state.get("query_type", ""),
        sources=final_state.get("sources", []),
        latency_ms=latency_ms,
    )

    if debug:
        console.print(final_state)

    console.print(
        Panel(
            final_state.get("final_answer", ""),
            title="Answer",
            border_style="cyan",
        )
    )

    sources = final_state.get("sources", [])
    if sources:
        console.print("[bold]Sources[/bold]")
        for source in sources:
            console.print(f"- {source}")

    retrieved_chunks = final_state.get("retrieved_chunks", [])
    if retrieved_chunks:
        console.print("[bold]Retrieved chunks[/bold]")
        for chunk in retrieved_chunks:
            console.print(f"- {_chunk_output(chunk)}")


def evaluate_command(config: Config, dataset_path: str, output_path: str) -> None:
    engine = get_engine(config.database_url)
    init_db(engine)

    embedder = build_embedder(config)
    vector_store = VectorStore(config, embedder)
    examples = load_examples(dataset_path)

    rows = run_agent_for_examples(config, engine, vector_store, examples)
    summary, score_rows, eval_run_id = run_ragas_evaluation(config, rows)

    merged_rows = []
    for row, score_row in zip(rows, score_rows, strict=False):
        merged = dict(row)
        merged["ragas_scores"] = score_row
        merged_rows.append(merged)

    persist_eval_result(engine, summary, merged_rows, output_path)
    render_eval_summary(summary, merged_rows, output_path)

    if config.langsmith_api_key:
        push_ragas_feedback_to_langsmith(merged_rows, eval_run_id=eval_run_id)
    else:
        console.print("[yellow]No LangSmith key — skipping feedback[/yellow]")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="knowledgeflow")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("ingest")

    query_parser = subparsers.add_parser("query")
    query_parser.add_argument("question")
    query_parser.add_argument("--debug", action="store_true")

    eval_parser = subparsers.add_parser("evaluate")
    eval_parser.add_argument("--dataset", default="evals/golden_dataset.json")
    eval_parser.add_argument("--output", default="output/eval_results.json")

    feedback_parser = subparsers.add_parser("feedback-test")
    feedback_parser.add_argument("--run-id", required=True)
    feedback_parser.add_argument("--key", default="ragas/test")
    feedback_parser.add_argument("--score", type=float, default=1.0)
    feedback_parser.add_argument("--comment", default="feedback test")

    return parser


def main() -> None:
    config = load_config()
    init_observability(config)

    parser = build_parser()
    args = parser.parse_args()

    if args.command == "ingest":
        ingest_command(config)
    elif args.command == "query":
        query_command(config, args.question, debug=args.debug)
    elif args.command == "evaluate":
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        evaluate_command(config, args.dataset, args.output)
    elif args.command == "feedback-test":
        test_feedback_for_run(
            args.run_id,
            key=args.key,
            score=args.score,
            comment=args.comment,
        )


if __name__ == "__main__":
    main()
