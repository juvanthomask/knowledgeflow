from __future__ import annotations

import json
import re
from typing import Any, Callable

from langchain_openai import ChatOpenAI

from knowledgeflow.agent.prompts import (
    ANSWER_PROMPT,
    REWRITER_PROMPT,
    ROUTER_PROMPT,
    SELF_CRITIQUE_PROMPT,
)
from knowledgeflow.chat.fast_path import build_greeting_response, is_greeting_message
from knowledgeflow.observability.metrics import (
    LLM_COMPLETION_TOKENS_TOTAL,
    LLM_PROMPT_TOKENS_TOTAL,
    LLM_TOTAL_TOKENS_TOTAL,
)
from knowledgeflow.observability.tracing import trace_node
from knowledgeflow.utils.rate_limit import run_with_rate_limit_backoff


def _make_llm(config) -> ChatOpenAI:
    return ChatOpenAI(
        model=config.model_name,
        api_key=config.github_token,
        base_url=config.github_models_base_url,
        max_retries=0,
    )


def _strip_json_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _get_content(response: Any) -> str:
    if hasattr(response, "content"):
        return str(response.content)
    return str(response)


def _record_token_usage(response: Any) -> None:
    usage = getattr(response, "usage_metadata", None) or getattr(response, "response_metadata", {}).get("token_usage", {})
    prompt_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    if prompt_tokens:
        LLM_PROMPT_TOKENS_TOTAL.inc(prompt_tokens)
    if completion_tokens:
        LLM_COMPLETION_TOKENS_TOTAL.inc(completion_tokens)
    if total_tokens:
        LLM_TOTAL_TOKENS_TOTAL.inc(total_tokens)


def make_query_router(config) -> Callable:
    llm = _make_llm(config)

    @trace_node("query_router")
    def query_router(state):
        def _call():
            response = (ROUTER_PROMPT | llm).invoke({"query": state["query"]})
            content = _strip_json_fences(_get_content(response))
            try:
                payload = json.loads(content)
                query_type = str(payload.get("query_type", "factual"))
            except Exception:
                query_type = "factual"
            return {"query_type": query_type}

        return run_with_rate_limit_backoff(
            _call,
            max_attempts=config.api_rate_limit_max_attempts,
            cooldown_seconds=config.api_rate_limit_cooldown_seconds,
        )

    return query_router


def make_fast_path_router() -> Callable:
    @trace_node("fast_path_router")
    def fast_path_router(state):
        message = str(state.get("original_query") or state.get("query") or "")
        if is_greeting_message(message):
            return {"fast_path": "greeting"}
        return {"fast_path": "normal"}

    return fast_path_router


def make_greeting_responder() -> Callable:
    @trace_node("greeting_responder")
    def greeting_responder(state):
        payload = build_greeting_response()
        payload["fast_path"] = "greeting"
        return payload

    return greeting_responder


def make_retriever_node(config, retriever) -> Callable:
    @trace_node("retriever")
    def retriever_node(state):
        def _call():
            chunks, context, sources = retriever.retrieve(state["query"])
            return {"retrieved_chunks": chunks, "context": context, "sources": sources}

        return run_with_rate_limit_backoff(
            _call,
            max_attempts=config.api_rate_limit_max_attempts,
            cooldown_seconds=config.api_rate_limit_cooldown_seconds,
        )

    return retriever_node


def make_answer_generator(config) -> Callable:
    llm = _make_llm(config)

    @trace_node("answer_generator")
    def answer_generator(state):
        def _call():
            response = (ANSWER_PROMPT | llm).invoke(
                {"context": state["context"], "question": state["original_query"]}
            )
            _record_token_usage(response)
            answer = _get_content(response).strip()
            return {"answer": answer, "final_answer": answer}

        return run_with_rate_limit_backoff(
            _call,
            max_attempts=config.api_rate_limit_max_attempts,
            cooldown_seconds=config.api_rate_limit_cooldown_seconds,
        )

    return answer_generator


def make_self_critique(config) -> Callable:
    llm = _make_llm(config)

    @trace_node("self_critique")
    def self_critique(state):
        def _call():
            response = (
                SELF_CRITIQUE_PROMPT | llm
            ).invoke(
                {
                    "question": state["original_query"],
                    "context": state["context"],
                    "answer": state["answer"],
                }
            )
            content = _strip_json_fences(_get_content(response))
            try:
                payload = json.loads(content)
                score = float(payload.get("confidence_score", 0.5))
                reasoning = str(payload.get("reasoning", ""))
            except Exception:
                score = 0.5
                reasoning = ""
            score = max(0.0, min(1.0, score))
            return {"confidence_score": score, "critique_reasoning": reasoning}

        return run_with_rate_limit_backoff(
            _call,
            max_attempts=config.api_rate_limit_max_attempts,
            cooldown_seconds=config.api_rate_limit_cooldown_seconds,
        )

    return self_critique


def make_query_rewriter(config) -> Callable:
    llm = _make_llm(config)

    @trace_node("query_rewriter")
    def query_rewriter(state):
        def _call():
            response = (REWRITER_PROMPT | llm).invoke(
                {
                    "original_query": state["original_query"],
                    "context": state["context"],
                    "critique_reasoning": state["critique_reasoning"],
                }
            )
            rewritten = _get_content(response).strip().strip('"').strip("'").strip("`")
            return {"query": rewritten, "retry_count": int(state["retry_count"]) + 1}

        return run_with_rate_limit_backoff(
            _call,
            max_attempts=config.api_rate_limit_max_attempts,
            cooldown_seconds=config.api_rate_limit_cooldown_seconds,
        )

    return query_rewriter
