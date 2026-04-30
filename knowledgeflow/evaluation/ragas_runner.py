"""Run KnowledgeFlow answers through RAGAS metrics."""

from __future__ import annotations

import json
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

from datasets import Dataset
from langchain_openai import ChatOpenAI
from ragas import evaluate
from ragas.run_config import RunConfig 
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper

warnings.filterwarnings("ignore", category=DeprecationWarning, module="ragas")
from ragas.metrics import answer_correctness, answer_relevancy, context_precision, context_recall, faithfulness
from rich.console import Console
from rich.table import Table
from sqlalchemy.orm import Session

from knowledgeflow.agent.graph import build_graph
from knowledgeflow.agent.state import AgentState
from knowledgeflow.config import Config
from knowledgeflow.evaluation.golden import GoldenExample
from knowledgeflow.ingestion.embedder import EmbedderService
from knowledgeflow.observability.logging_config import get_logger
from knowledgeflow.observability.metrics import QUERIES_TOTAL, QUERY_LATENCY_SECONDS
from knowledgeflow.retrieval.retriever import Retriever
from knowledgeflow.storage.cache import InMemoryCache
from knowledgeflow.storage.database import EvalRun, log_query
from knowledgeflow.storage.vector_store import VectorStore
from knowledgeflow.utils.rate_limit import run_with_rate_limit_backoff

from langsmith import client

console = Console()
logger = get_logger(__name__)


def _initial_state(question: str) -> AgentState:
    """Create a fresh LangGraph state for one evaluation question."""

    return {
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


def _make_ragas_llm(config: Config) -> LangchainLLMWrapper:
    """Create the evaluator LLM using the same GitHub Models config."""

    llm = ChatOpenAI(
        model=config.model_name,
        api_key=config.github_token,
        base_url=config.github_models_base_url,
        max_retries=0,
    )
    return LangchainLLMWrapper(llm)


def _make_ragas_embeddings(config: Config) -> LangchainEmbeddingsWrapper:
    """Create evaluator embeddings using the same embedding model as retrieval."""

    embeddings = EmbedderService(config).get_embeddings()
    return LangchainEmbeddingsWrapper(embeddings)


def _json_safe(value: Any) -> Any:
    """Convert non-JSON-native values into serializable equivalents."""

    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "isoformat") and callable(getattr(value, "isoformat")):
        try:
            return value.isoformat()
        except Exception:
            return str(value)
    return value


def run_agent_for_examples(
    config: Config,
    engine: Any,
    vector_store: VectorStore,
    examples: list[GoldenExample],
) -> list[dict[str, Any]]:
    """Run the KnowledgeFlow graph over every golden example."""

    cache = InMemoryCache(config.cache_ttl)
    retriever = Retriever(vector_store, cache, config)
    agent = build_graph(config, retriever, cache)
    rows: list[dict[str, Any]] = []

    for example in examples:
        start = time.perf_counter()
        final_state = agent.invoke(_initial_state(example.question))
        latency_ms = (time.perf_counter() - start) * 1000
        final_state["latency_ms"] = latency_ms
        QUERY_LATENCY_SECONDS.observe(latency_ms / 1000)
        QUERIES_TOTAL.labels(query_type=final_state["query_type"], status="success").inc()

        with Session(engine) as session:
            log_query(session, final_state, latency_ms)

        retrieved_contexts = [doc.page_content for doc in final_state["retrieved_chunks"]]
        rows.append(
            {
                "id": example.id,
                "user_input": example.question,
                "response": final_state["final_answer"],
                "retrieved_contexts": retrieved_contexts,
                "reference": example.reference,
                "expected_sources": example.expected_sources,
                "actual_sources": final_state["sources"],
                "query_type": final_state["query_type"],
                "confidence_score": final_state["confidence_score"],
                "retry_count": final_state["retry_count"],
                "latency_ms": latency_ms,
            }
        )
        logger.info(
            "eval_example_completed",
            example_id=example.id,
            query_type=final_state["query_type"],
            confidence_score=final_state["confidence_score"],
            latency_ms=latency_ms,
        )

    return rows


def run_ragas_evaluation(
    config: Config,
    rows: list[dict[str, Any]],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Score generated answers with RAGAS and return summary plus row scores."""

    dataset = Dataset.from_list(
        [
            {
                "user_input": row["user_input"],
                "response": row["response"],
                "retrieved_contexts": row["retrieved_contexts"],
                "reference": row["reference"],
            }
            for row in rows
        ]
    )
    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
        answer_correctness,
    ]
    run_config = RunConfig(
        timeout=180,
        max_retries=1,
        max_wait=config.api_rate_limit_cooldown_seconds,
        max_workers=1
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module="ragas")
        time.sleep(65)
        result = run_with_rate_limit_backoff(
            lambda: evaluate(
                dataset=dataset,
                metrics=metrics,
                llm=_make_ragas_llm(config),
                embeddings=_make_ragas_embeddings(config),
                run_config=run_config,
                raise_exceptions=False,
            ),
            label="ragas_evaluate",
            min_delay_seconds=config.api_rate_limit_cooldown_seconds,
            max_attempts=config.api_rate_limit_max_attempts,
        )

    scores_df = result.to_pandas()
    metric_cols = [m.name for m in metrics]
    summary = {
        col: float(scores_df[col].mean())
        for col in metric_cols
        if col in scores_df.columns
    }
    score_rows = scores_df.to_dict(orient="records")

    # summary = {key: float(value) for key, value in dict(result).items()}
    # score_rows = result.to_pandas().to_dict(orient="records")
    return summary, score_rows


def persist_eval_result(
    engine: Any,
    summary: dict[str, float],
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Write eval results to JSON and store a compact SQLite eval run."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(_json_safe({"summary": summary, "rows": rows}), indent=2),
        encoding="utf-8",
    )
    with Session(engine) as session:
        eval_run = EvalRun(
            faithfulness=summary.get("faithfulness", 0.0),
            answer_relevancy=summary.get("answer_relevancy", 0.0),
            notes=json.dumps(
                {
                    "output_path": str(output_path),
                    "context_precision": summary.get("context_precision", 0.0),
                    "context_recall": summary.get("context_recall", 0.0),
                    "answer_correctness": summary.get("answer_correctness", 0.0),
                    "examples": len(rows),
                }
            ),
        )
        session.add(eval_run)
        session.commit()
    logger.info("eval_result_persisted", path=str(output_path), examples=len(rows))


def render_eval_summary(summary: dict[str, float], rows: list[dict[str, Any]], output_path: Path) -> None:
    """Render a compact evaluation report in the terminal."""

    summary_table = Table(title="RAGAS Evaluation Summary")
    summary_table.add_column("Metric", style="cyan")
    summary_table.add_column("Score", justify="right")
    for metric_name, score in summary.items():
        summary_table.add_row(metric_name, f"{score:.3f}")
    console.print(summary_table)

    detail_table = Table(title="Golden Dataset Runs")
    detail_table.add_column("ID", style="cyan")
    detail_table.add_column("Type")
    detail_table.add_column("Confidence", justify="right")
    detail_table.add_column("Retries", justify="right")
    detail_table.add_column("Latency", justify="right")
    for row in rows:
        detail_table.add_row(
            row["id"],
            row["query_type"],
            f"{row['confidence_score']:.2f}",
            str(row["retry_count"]),
            f"{row['latency_ms']:.0f}ms",
        )
    console.print(detail_table)
    console.print(f"[green]Evaluation written to[/green] {output_path}")
