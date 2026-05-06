from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ChatMessageSchema(BaseModel):
    """Serializes a chat message for API responses."""

    model_config = ConfigDict(from_attributes=True)

    role: str
    content: str
    timestamp: datetime


class ChatSessionSchema(BaseModel):
    """Serializes a chat session and its message history."""

    model_config = ConfigDict(from_attributes=True)

    session_id: str
    messages: list[ChatMessageSchema] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class CreateSessionResponse(BaseModel):
    """Represents the response payload for session creation."""

    session_id: str
    created_at: datetime


class ChatMessageRequest(BaseModel):
    """Represents the payload for a chat message request."""

    message: str


class ChatMessageResponse(BaseModel):
    """Represents the response payload for a chat message exchange."""

    session_id: str
    answer: str
    sources: list[str]
    query_type: str
    retry_count: int
    confidence_score: float
    message_index: int


class ChatHistoryResponse(BaseModel):
    """Represents the full message history for a chat session."""

    session_id: str
    messages: list[ChatMessageSchema] = Field(default_factory=list)


class DeleteSessionResponse(BaseModel):
    """Represents the response payload for deleting a chat session."""

    session_id: str
    deleted: bool


class ErrorResponse(BaseModel):
    """Represents a structured API error response."""

    error: str
    detail: str
