"""LangGraph node factories and node implementations."""

from __future__ import annotations

import json
from collections.abc import Callable
from json import JSONDecodeError

from langchain_openai import ChatOpenAI
from rich.console import Console

from knowledgeflow.agent.prompts import (
    ANSWER_PROMPT,
    REWRITER_PROMPT,
    ROUTER_PROMPT,
    SELF_CRITIQUE_PROMPT,
)
from knowledgeflow.agent.state import AgentState
from knowledgeflow.config import Config
from knowledgeflow.observability.logging_config import get_logger
from knowledgeflow.observability.metrics import (
    CONFIDENCE_SCORE,
    LLM_CALLS_TOTAL,
    RETRIES_TOTAL,
    RETRIEVAL_CHUNK_COUNT,
    TOKENS_USED_TOTAL,
)
from knowledgeflow.observability.tracing import trace_node
from knowledgeflow.utils.rate_limit import run_with_rate_limit_backoff
from knowledgeflow.retrieval.retriever import Retriever

console = Console()
logger = get_logger(__name__)


def _make_llm(config: Config) -> ChatOpenAI:
    """Create a GitHub Models OpenAI-compatible chat client."""

    return ChatOpenAI(
        model=config.model_name,
        api_key=config.github_token,
        base_url=config.github_models_base_url,
        max_retries=0,
    )


def make_query_router(config: Config) -> Callable[[AgentState], dict[str, str]]:
    """Build the query-router node with the LLM dependency closed over."""

    llm = _make_llm(config)

    @trace_node("query_router")
    def query_router(state: AgentState) -> dict[str, str]:
        """Classify the user query into one retrieval strategy label."""

        response = run_with_rate_limit_backoff(
            lambda: (ROUTER_PROMPT | llm).invoke({"query": state["query"]}),
            label="query_router",
            min_delay_seconds=config.api_rate_limit_cooldown_seconds,
            max_attempts=config.api_rate_limit_max_attempts,
        )
        LLM_CALLS_TOTAL.labels(node="query_router").inc()
        raw_response = str(response.content)
        try:
            parsed = json.loads(raw_response)
            query_type = parsed.get("query_type", "factual")
            reasoning = parsed.get("reasoning", "No reasoning provided.")
        except JSONDecodeError:
            query_type = "factual"
            reasoning = "Router returned invalid JSON, so factual was used as the fallback."
            logger.warning("router_json_parse_failed", raw_response=raw_response)

        if query_type not in {"factual", "summarisation", "multi_hop"}:
            logger.warning("router_invalid_query_type", query_type=query_type)
            query_type = "factual"

        logger.info("query_routed", query_type=query_type, reasoning=reasoning)
        console.print(f"Query type: [cyan]{query_type}[/cyan] - {reasoning}")
        return {"query_type": query_type}

    return query_router


def make_retriever_node(retriever: Retriever) -> Callable[[AgentState], dict[str, object]]:
    """Build the retrieval node with the retriever dependency closed over."""

    @trace_node("retriever")
    def retriever_node(state: AgentState) -> dict[str, object]:
        """Retrieve chunks and produce LLM-ready context plus sources."""

        chunks = retriever.retrieve(state["query"])
        context = retriever.format_context(chunks)
        sources = retriever.build_sources(chunks)
        RETRIEVAL_CHUNK_COUNT.observe(len(chunks))
        retry_count = state["retry_count"]
        if retry_count > 0:
            console.print(f"[yellow]Retry {retry_count}: {len(chunks)} chunks retrieved[/yellow]")
        else:
            console.print(f"Retrieved [cyan]{len(chunks)}[/cyan] chunks")
        logger.info(
            "retriever_node_completed",
            chunk_count=len(chunks),
            cache_hit=retriever.last_cache_hit,
            retry_count=retry_count,
        )
        return {"retrieved_chunks": chunks, "context": context, "sources": sources}

    return retriever_node


def make_answer_generator(config: Config) -> Callable[[AgentState], dict[str, str]]:
    """Build the answer-generation node with the LLM dependency closed over."""

    llm = _make_llm(config)

    @trace_node("answer_generator")
    def answer_generator_node(state: AgentState) -> dict[str, str]:
        """Generate a grounded answer using the original question and context."""

        response = run_with_rate_limit_backoff(
            lambda: (ANSWER_PROMPT | llm).invoke(
                {"question": state["original_query"], "context": state["context"]}
            ),
            label="answer_generator",
            min_delay_seconds=config.api_rate_limit_cooldown_seconds,
            max_attempts=config.api_rate_limit_max_attempts,
        )
        answer = str(response.content)
        usage = response.response_metadata.get("token_usage", {})
        TOKENS_USED_TOTAL.labels(node="answer_generator", token_type="prompt").inc(
            usage.get("prompt_tokens", 0)
        )
        TOKENS_USED_TOTAL.labels(node="answer_generator", token_type="completion").inc(
            usage.get("completion_tokens", 0)
        )
        LLM_CALLS_TOTAL.labels(node="answer_generator").inc()
        logger.info(
            "answer_generated",
            answer_length=len(answer),
            query_type=state["query_type"],
            retry_count=state["retry_count"],
        )
        return {"answer": answer, "final_answer": answer}

    return answer_generator_node


def make_self_critique(config: Config) -> Callable[[AgentState], dict[str, float | str]]:
    """Build the self-critique node with the LLM dependency closed over."""

    llm = _make_llm(config)

    @trace_node("self_critique")
    def self_critique_node(state: AgentState) -> dict[str, float | str]:
        """Score answer faithfulness and decide whether retrieval should retry.

        Why self-critique matters:
        Without this node the agent blindly returns whatever the LLM generates.
        Self-critique catches cases where retrieved chunks are off-topic and
        the LLM has started hallucinating to fill the gap. A low score here
        means: the answer is not grounded - we should retrieve better context.
        """

        response = run_with_rate_limit_backoff(
            lambda: (SELF_CRITIQUE_PROMPT | llm).invoke(
                {
                    "question": state["original_query"],
                    "context": state["context"],
                    "answer": state["answer"],
                }
            ),
            label="self_critique",
            min_delay_seconds=config.api_rate_limit_cooldown_seconds,
            max_attempts=config.api_rate_limit_max_attempts,
        )
        raw_response = str(response.content)
        try:
            parsed = json.loads(raw_response)
            score = float(parsed.get("confidence_score", 0.5))
            reasoning = parsed.get("reasoning", "No reasoning provided.")
        except (JSONDecodeError, ValueError, TypeError):
            score = 0.5
            reasoning = "Critique returned invalid JSON, so a neutral score was used."
            logger.warning("critique_json_parse_failed", raw_response=raw_response)

        score = max(0.0, min(1.0, score))
        CONFIDENCE_SCORE.set(score)
        LLM_CALLS_TOTAL.labels(node="self_critique").inc()
        will_retry = score < config.confidence_threshold and state["retry_count"] < config.max_retries
        logger.info("self_critique_completed", confidence_score=score, reasoning=reasoning, will_retry=will_retry)
        if score >= config.confidence_threshold:
            console.print(f"[green]Confidence: {score:.2f} OK[/green]")
        else:
            console.print(f"[yellow]Confidence: {score:.2f} - will retry[/yellow]")
        return {"confidence_score": score, "critique_reasoning": reasoning}

    return self_critique_node


def make_query_rewriter(config: Config) -> Callable[[AgentState], dict[str, str | int]]:
    """Build the query-rewriter node with the LLM dependency closed over."""

    llm = _make_llm(config)

    @trace_node("query_rewriter")
    def query_rewriter_node(state: AgentState) -> dict[str, str | int]:
        """Rewrite the original query to improve the next retrieval attempt."""

        response = run_with_rate_limit_backoff(
            lambda: (REWRITER_PROMPT | llm).invoke(
                {
                    "original_query": state["original_query"],
                    "context": state["context"],
                    "critique_reasoning": state["critique_reasoning"],
                }
            ),
            label="query_rewriter",
            min_delay_seconds=config.api_rate_limit_cooldown_seconds,
            max_attempts=config.api_rate_limit_max_attempts,
        )
        rewritten = str(response.content).strip().strip('"').strip("'")
        new_retry_count = state["retry_count"] + 1
        RETRIES_TOTAL.inc()
        LLM_CALLS_TOTAL.labels(node="query_rewriter").inc()
        logger.info(
            "query_rewritten",
            original_query=state["original_query"],
            rewritten_query=rewritten,
            new_retry_count=new_retry_count,
        )
        console.print(f"[yellow]Rewriting: '{state['original_query']}' -> '{rewritten}'[/yellow]")
        return {"query": rewritten, "retry_count": new_retry_count}

    return query_rewriter_node
