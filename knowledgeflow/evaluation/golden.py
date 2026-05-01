from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class GoldenExample:
    id: str
    question: str
    ground_truth: str
    expected_sources: list[str] | None = None


def load_examples(path: str) -> list[GoldenExample]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    examples = []
    for item in payload:
        ground_truth = item.get("ground_truth", item.get("reference", ""))
        examples.append(
            GoldenExample(
                id=str(item["id"]),
                question=str(item["question"]),
                ground_truth=str(ground_truth),
                expected_sources=list(item.get("expected_sources", [])) or None,
            )
        )
    return examples
