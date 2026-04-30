"""Golden dataset loading for repeatable RAG evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class GoldenExample:
    """One manually curated evaluation example."""

    id: str
    question: str
    reference: str
    expected_sources: list[str]


def load_golden_dataset(path: Path) -> list[GoldenExample]:
    """Load golden examples from a JSON file."""

    raw_examples = json.loads(path.read_text(encoding="utf-8"))
    return [
        GoldenExample(
            id=str(item["id"]),
            question=str(item["question"]),
            reference=str(item["reference"]),
            expected_sources=[str(source) for source in item.get("expected_sources", [])],
        )
        for item in raw_examples
    ]
