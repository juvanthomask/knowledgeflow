from __future__ import annotations

import json
import math
import statistics
import re
from pathlib import Path
from typing import Any

from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.tracers.context import tracing_v2_enabled
from langsmith import Client as LangSmithClient
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_correctness,
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.run_config import RunConfig
from rich.console import Console
from rich.table import Table

from knowledgeflow.agent.graph import build_graph, initial_state
from knowledgeflow.evaluation.golden import GoldenExample
from knowledgeflow.observability.logging_config import get_logger
from knowledgeflow.storage.cache import TTLCache
from knowledgeflow.storage.database import log_eval_run
from knowledgeflow.retrieval.retriever import Retriever


console = Console()
logger = get_logger(__name__)

RAGAS_METRIC_KEYS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
]


def _make_eval_llm(config) -> LangchainLLMWrapper:
    llm = ChatOpenAI(
        model=config.model_name,
        api_key=config.github_token,
        base_url=config.github_models_base_url,
        temperature=0,
        max_retries=0,
    )
    return LangchainLLMWrapper(llm, run_config=RunConfig(timeout=180, max_retries=1))


def _make_eval_embeddings(config) -> LangchainEmbeddingsWrapper:
    kwargs: dict[str, Any] = {
        "model": config.embedding_model,
        "api_key": config.github_token,
        "base_url": config.github_models_base_url,
        "max_retries": 0,
    }
    if "text-embedding-3" in config.embedding_model:
        kwargs["dimensions"] = config.qdrant_vector_size
    embeddings = OpenAIEmbeddings(**kwargs)
    return LangchainEmbeddingsWrapper(embeddings, run_config=RunConfig(timeout=180, max_retries=1))


def run_agent_for_examples(config, engine, vector_store, examples: list[GoldenExample]):
    cache = TTLCache(ttl_seconds=config.cache_ttl)
    retriever = Retriever(config, vector_store, cache)
    graph = build_graph(config, retriever, cache)
    ls_client = LangSmithClient() if config.langsmith_api_key else None

    rows: list[dict[str, Any]] = []
    for example in examples:
        with tracing_v2_enabled(
            project_name=config.langsmith_project,
            client=ls_client,
        ) as tracer:
            final_state = graph.invoke(initial_state(example.question))
        run_url = tracer.get_run_url() if tracer else None
        run_id = _extract_run_id_from_run_url(run_url) if run_url else None
        retrieved_chunks = final_state.get("retrieved_chunks", []) or []
        retrieved_contexts = [getattr(chunk, "page_content", str(chunk)) for chunk in retrieved_chunks]
        row = {
            "id": example.id,
            "question": example.question,
            "ground_truth": example.ground_truth,
            "answer": final_state.get("answer", ""),
            "run_id": str(run_id) if run_id else "",
            "run_url": run_url or "",
            "retrieved_contexts": retrieved_contexts,
            "context": final_state.get("context", ""),
            "sources": final_state.get("sources", []),
            "query_type": final_state.get("query_type", ""),
            "retry_count": final_state.get("retry_count", 0),
        }
        rows.append(row)
        logger.info("eval_example_completed", example_id=example.id, run_id=str(run_id) if run_id else None)
    return rows


def _extract_run_id_from_run_url(run_url: str) -> str | None:
    match = re.search(r"/r/([0-9a-fA-F-]{36})(?:\?|$)", run_url)
    if match:
        return match.group(1)
    return None


def _mean_or_none(values: list[float]) -> float | None:
    usable = [value for value in values if value is not None and not math.isnan(value)]
    if not usable:
        return None
    return float(statistics.mean(usable))


def run_ragas_evaluation(config, rows):
    dataset_rows = [
        {
            "question": row["question"],
            "answer": row["answer"],
            "contexts": row["retrieved_contexts"],
            "ground_truth": row["ground_truth"],
        }
        for row in rows
    ]
    dataset = Dataset.from_list(dataset_rows)
    eval_run_id = None
    with tracing_v2_enabled(
        project_name=config.langsmith_project,
        client=LangSmithClient() if config.langsmith_api_key else None,
    ) as tracer:
        result = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
                answer_correctness,
            ],
            llm=_make_eval_llm(config),
            embeddings=_make_eval_embeddings(config),
            run_config=RunConfig(
                timeout=180,
                max_retries=1,
                max_workers=1,
                max_wait=config.api_rate_limit_cooldown_seconds,
            ),
        )
        run_url = tracer.get_run_url() if tracer else None
        eval_run_id = _extract_run_id_from_run_url(run_url) if run_url else None

    scores = getattr(result, "scores", [])
    if scores and isinstance(scores[0], dict):
        score_rows = list(scores)
    elif hasattr(result, "to_pandas"):
        score_rows = result.to_pandas().to_dict(orient="records")
    else:
        score_rows = list(scores)

    summary = {
        metric: _mean_or_none(
            [float(row.get(metric)) for row in score_rows if row.get(metric) is not None]
        )
        for metric in RAGAS_METRIC_KEYS
    }
    normalized_rows = [
        {metric: row.get(metric) for metric in RAGAS_METRIC_KEYS}
        for row in score_rows
    ]
    return summary, normalized_rows, eval_run_id


def push_ragas_feedback_to_langsmith(merged_rows, eval_run_id: str | None = None):
    client = LangSmithClient()
    pushed = 0
    skipped = 0

    for row in merged_rows:
        target_run_id = eval_run_id or row.get("run_id")
        if not target_run_id:
            logger.warning("ragas_feedback_skipped_no_run_id", example_id=row.get("id"))
            skipped += len(RAGAS_METRIC_KEYS)
            continue

        try:
            run = client.read_run(target_run_id)
        except Exception as exc:
            logger.warning(
                "ragas_feedback_skipped_run_lookup_failed",
                example_id=row.get("id"),
                run_id=target_run_id,
                error=str(exc),
            )
            skipped += len(RAGAS_METRIC_KEYS)
            continue

        trace_id = getattr(run, "trace_id", None) or run_id
        session_id = getattr(run, "session_id", None)
        start_time = getattr(run, "start_time", None)

        scores = row.get("ragas_scores", {}) or {}
        for metric_key in RAGAS_METRIC_KEYS:
            score = scores.get(metric_key)
            if score is None or score != score:
                skipped += 1
                continue
            client.create_feedback(
                run_id=target_run_id,
                key=f"ragas/{metric_key}",
                score=float(score),
                comment=f"RAGAS eval — example: {row['id']}",
                trace_id=trace_id,
                session_id=session_id,
                start_time=start_time,
            )
            pushed += 1

        logger.info("ragas_feedback_pushed", run_id=target_run_id, example_id=row.get("id"))

    logger.info("ragas_feedback_complete", pushed=pushed, skipped=skipped)
    console.print(f"[green]Pushed {pushed} RAGAS feedback items; skipped {skipped}.[/green]")


def test_feedback_for_run(run_id: str, key: str = "ragas/test", score: float = 1.0, comment: str = "feedback test"):
    client = LangSmithClient()
    run = client.read_run(run_id)
    trace_id = getattr(run, "trace_id", None) or run_id
    session_id = getattr(run, "session_id", None)
    start_time = getattr(run, "start_time", None)
    feedback = client.create_feedback(
        run_id=run_id,
        key=key,
        score=float(score),
        comment=comment,
        trace_id=trace_id,
        session_id=session_id,
        start_time=start_time,
    )
    logger.info(
        "feedback_test_created",
        run_id=run_id,
        trace_id=str(trace_id),
        session_id=str(session_id) if session_id else None,
        feedback_id=str(getattr(feedback, "id", "")),
    )
    console.print(
        f"[green]Created feedback {getattr(feedback, 'id', '')} for run {run_id} in session {session_id or trace_id}.[/green]"
    )
    return feedback


def persist_eval_result(engine, summary, rows, output_path):
    payload = {"summary": summary, "rows": rows}
    Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log_eval_run(engine, summary_json=summary, rows=rows, output_path=output_path)


def render_eval_summary(summary, rows, output_path):
    metric_table = Table(title=f"RAGAS Summary: {output_path}")
    metric_table.add_column("Metric")
    metric_table.add_column("Score")
    for metric, score in summary.items():
        metric_table.add_row(metric, "NaN" if score is None else f"{score:.4f}")
    console.print(metric_table)

    example_table = Table(title="Per-example scores")
    example_table.add_column("Example")
    for metric in RAGAS_METRIC_KEYS:
        example_table.add_column(metric)
    for row in rows:
        score_values = row.get("ragas_scores", {}) or {}
        example_table.add_row(
            str(row.get("id")),
            *[
                "NaN" if score_values.get(metric) is None else f"{float(score_values.get(metric)):.4f}"
                for metric in RAGAS_METRIC_KEYS
            ],
        )
    console.print(example_table)
