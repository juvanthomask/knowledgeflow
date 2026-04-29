"""Structured logging configuration for KnowledgeFlow.

Why structlog over standard logging?
Standard Python logging emits unstructured strings - hard to search
in log aggregators. structlog emits JSON with consistent fields:
timestamp, level, event, and any context you bind.
Every log line is queryable: grep '"node": "retriever"' app.log
"""

from __future__ import annotations

import logging
import sys

import structlog
from structlog.stdlib import BoundLogger


def setup_logging(log_level: str = "INFO") -> None:
    """Configure JSON structured logging for the whole application."""

    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(format="%(message)s", level=level, stream=sys.stderr)
    structlog.configure(
        processors=[
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> BoundLogger:
    """Return a structlog bound logger by name."""

    return structlog.get_logger(name)
