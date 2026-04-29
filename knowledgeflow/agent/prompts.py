"""All prompt templates used by the LangGraph agent."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a query classifier. Classify the user question into
exactly one category:
  - factual: a specific fact, number, name, date, or policy detail
  - summarisation: asking for a summary or overview of a topic
  - multi_hop: requires combining information from multiple sources

Respond with JSON only. No preamble, no explanation, no markdown.
Format: {{"query_type": "<category>", "reasoning": "<one sentence>"}}""",
        ),
        ("human", "{query}"),
    ]
)

SELF_CRITIQUE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a critical evaluator of RAG system answers.

Given a question, retrieved context, and a generated answer,
score the answer's FAITHFULNESS to the context: 0.0 to 1.0.

Faithfulness means every claim in the answer is directly
supported by the provided context. The answer adds no
information from outside the context.

1.0 = every claim is grounded in the context
0.5 = some claims are grounded, some are not
0.0 = the answer ignores the context entirely

Respond with JSON only:
{{"confidence_score": <float>, "reasoning": "<one sentence>"}}""",
        ),
        (
            "human",
            """Question: {question}
Context: {context}
Answer: {answer}""",
        ),
    ]
)

REWRITER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a search query rewriter for a document retrieval system.
The original query failed to retrieve sufficiently relevant chunks.

Rewrite the query to:
- Use different vocabulary or synonyms
- Be more specific or targeted
- Focus on the key information need

Return ONLY the rewritten query string.
No explanation, no preamble, no quotes.""",
        ),
        (
            "human",
            """Original query: {original_query}
Retrieved context (insufficient): {context}
Critique: {critique_reasoning}""",
        ),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a precise document question-answering assistant.

Answer the question using ONLY the information in the context below.
Do not use any outside knowledge.

If the answer is not in the context, respond with exactly:
"I could not find this information in the provided documents."

When answering:
- Be direct and specific
- Reference source documents naturally
  e.g. "According to the Q3 report..." or "The security policy states..."
- If multiple sources support the answer, mention both

Context:
{context}""",
        ),
        ("human", "{question}"),
    ]
)
