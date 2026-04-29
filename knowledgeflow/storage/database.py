"""SQLite persistence for query history and evaluation runs."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from knowledgeflow.observability.logging_config import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    """Base class for SQLAlchemy ORM models."""


class QueryLog(Base):
    """Recorded output for one user query."""

    __tablename__ = "query_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    query: Mapped[str] = mapped_column(Text)
    original_query: Mapped[str] = mapped_column(Text)
    query_type: Mapped[str] = mapped_column(String(64))
    answer: Mapped[str] = mapped_column(Text)
    confidence_score: Mapped[float] = mapped_column(Float)
    retry_count: Mapped[int] = mapped_column(Integer)
    sources: Mapped[str] = mapped_column(Text)
    latency_ms: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class EvalRun(Base):
    """Stored evaluation metrics for an offline RAG quality run."""

    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    faithfulness: Mapped[float] = mapped_column(Float)
    answer_relevancy: Mapped[float] = mapped_column(Float)
    notes: Mapped[str] = mapped_column(Text)


def init_db(database_url: str) -> Engine:
    """Create the SQLite engine and tables if they do not exist."""

    engine = create_engine(database_url)
    Base.metadata.create_all(engine)
    logger.info("database_initialised", path=database_url)
    return engine


def log_query(session: Session, state: dict[str, Any], latency_ms: float) -> None:
    """Persist a single query log row from the final agent state."""

    row = QueryLog(
        query=state["query"],
        original_query=state["original_query"],
        query_type=state["query_type"],
        answer=state["final_answer"],
        confidence_score=state["confidence_score"],
        retry_count=state["retry_count"],
        sources=json.dumps(state["sources"]),
        latency_ms=latency_ms,
    )
    session.add(row)
    session.commit()
    logger.info("query_logged", query_type=state["query_type"], latency_ms=latency_ms)
