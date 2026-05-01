from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from knowledgeflow.observability.logging_config import get_logger


logger = get_logger(__name__)


class Base(DeclarativeBase):
    pass


class QueryLog(Base):
    __tablename__ = "query_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    query_type: Mapped[str] = mapped_column(String(64), default="factual")
    sources_json: Mapped[str] = mapped_column(Text, default="[]")
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    summary_json: Mapped[str] = mapped_column(Text)
    rows_json: Mapped[str] = mapped_column(Text)
    output_path: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


def get_engine(database_url: str):
    return create_engine(database_url, future=True)


def init_db(engine) -> None:
    Base.metadata.create_all(engine)


def log_query(engine, run_id, question, answer, query_type, sources, latency_ms) -> None:
    Session = sessionmaker(bind=engine, future=True)
    with Session() as session:
        session.add(
            QueryLog(
                run_id=run_id,
                question=question,
                answer=answer,
                query_type=query_type,
                sources_json=json.dumps(sources),
                latency_ms=float(latency_ms),
            )
        )
        session.commit()


def log_eval_run(engine, summary_json, rows, output_path) -> None:
    Session = sessionmaker(bind=engine, future=True)
    with Session() as session:
        session.add(
            EvalRun(
                summary_json=json.dumps(summary_json),
                rows_json=json.dumps(rows),
                output_path=str(output_path),
            )
        )
        session.commit()
        logger.info("eval_run_logged", output_path=str(output_path))

