from __future__ import annotations

from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from knowledgeflow.agent.state import initial_state
from knowledgeflow.chat.context import build_context_query
from knowledgeflow.chat.schemas import (
    ChatHistoryResponse,
    ChatMessageRequest,
    ChatMessageResponse,
    ChatMessageSchema,
    CreateSessionResponse,
    DeleteSessionResponse,
)
from knowledgeflow.chat.session import ChatMessage, ChatSession
from knowledgeflow.observability.logging_config import get_logger
from knowledgeflow.storage.database import log_query


logger = get_logger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _to_schema(message: ChatMessage) -> ChatMessageSchema:
    return ChatMessageSchema.model_validate(message, from_attributes=True)


@router.post("/session", response_model=CreateSessionResponse)
async def create_session(request: Request) -> CreateSessionResponse:
    """Creates a new chat session and stores it in the configured session store."""

    session_id = str(uuid4())
    now = _utcnow()
    session = ChatSession(session_id=session_id, created_at=now, updated_at=now)
    await run_in_threadpool(request.app.state.session_store.save, session)
    return CreateSessionResponse(session_id=session_id, created_at=now)


@router.post("/session/{session_id}/message", response_model=ChatMessageResponse)
async def send_message(
    session_id: str,
    payload: ChatMessageRequest,
    request: Request,
) -> ChatMessageResponse:
    """Processes a chat message, updates session memory, and returns the model answer."""

    session = await run_in_threadpool(request.app.state.session_store.get, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    context_query = build_context_query(session, payload.message)
    run_id = str(uuid4())
    started = perf_counter()
    final_state = await run_in_threadpool(
        request.app.state.graph.invoke,
        initial_state(context_query, original_query=payload.message),
        config={"run_id": run_id},
    )
    latency_ms = (perf_counter() - started) * 1000.0

    answer = str(final_state.get("final_answer", ""))
    sources = list(final_state.get("sources", []))
    query_type = str(final_state.get("query_type", "factual"))
    retry_count = int(final_state.get("retry_count", 0))
    confidence_score = float(final_state.get("confidence_score", 0.0))

    user_message = ChatMessage(role="user", content=payload.message, timestamp=_utcnow())
    assistant_message = ChatMessage(role="assistant", content=answer, timestamp=_utcnow())
    session.messages.extend([user_message, assistant_message])
    session.updated_at = assistant_message.timestamp

    await run_in_threadpool(request.app.state.session_store.save, session)
    await run_in_threadpool(
        log_query,
        request.app.state.engine,
        run_id=run_id,
        question=payload.message,
        answer=answer,
        query_type=query_type,
        sources=sources,
        latency_ms=latency_ms,
    )

    message_index = len(session.messages) - 1
    logger.info(
        "chat_message_processed",
        session_id=session_id,
        message_index=message_index,
        query_type=query_type,
    )
    return ChatMessageResponse(
        session_id=session_id,
        answer=answer,
        sources=sources,
        query_type=query_type,
        retry_count=retry_count,
        confidence_score=confidence_score,
        message_index=message_index,
    )


@router.get("/session/{session_id}/history", response_model=ChatHistoryResponse)
async def get_history(session_id: str, request: Request) -> ChatHistoryResponse:
    """Returns the full message history for a chat session."""

    session = await run_in_threadpool(request.app.state.session_store.get, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return ChatHistoryResponse(
        session_id=session.session_id,
        messages=[_to_schema(message) for message in session.messages],
    )


@router.delete("/session/{session_id}", response_model=DeleteSessionResponse)
async def delete_session(session_id: str, request: Request) -> DeleteSessionResponse:
    """Deletes a chat session and its stored conversation history."""

    exists = await run_in_threadpool(request.app.state.session_store.exists, session_id)
    if not exists:
        raise HTTPException(status_code=404, detail="Session not found")
    await run_in_threadpool(request.app.state.session_store.delete, session_id)
    return DeleteSessionResponse(session_id=session_id, deleted=True)
