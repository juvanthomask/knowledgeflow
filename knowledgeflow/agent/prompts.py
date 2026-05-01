from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate


ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a query classifier. Classify the query into exactly one of: factual, summarisation, multi_hop. Respond ONLY with valid JSON (no markdown fences): {{\"query_type\": \"...\", \"reasoning\": \"...\"}}",
        ),
        ("user", "{query}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. Answer using ONLY the provided context. Context: {context}",
        ),
        ("user", "{question}"),
    ]
)

SELF_CRITIQUE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a grounding evaluator. Score how well the answer is grounded in the context on a scale 0.0 to 1.0. Respond ONLY with valid JSON (no markdown fences): {{\"confidence_score\": 0.0-1.0, \"reasoning\": \"...\"}}",
        ),
        ("user", "Question: {question}\nContext: {context}\nAnswer: {answer}"),
    ]
)

REWRITER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a query rewriter. Rewrite the query to improve retrieval. Respond with ONLY the rewritten query string, nothing else.",
        ),
        (
            "user",
            "Original query: {original_query}\nContext retrieved: {context}\nWhy it failed: {critique_reasoning}",
        ),
    ]
)
