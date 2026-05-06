from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from knowledgeflow.agent.graph import build_graph, initial_state
from knowledgeflow.chat.fast_path import is_greeting_message


class _FailingRetriever:
    def retrieve(self, query: str):  # pragma: no cover - exercised indirectly
        raise AssertionError("retriever should not be called for greetings")


class FastPathGreetingTests(unittest.TestCase):
    def test_detects_simple_greetings(self) -> None:
        self.assertTrue(is_greeting_message("hello"))
        self.assertTrue(is_greeting_message("Hi there!"))
        self.assertTrue(is_greeting_message("good morning"))
        self.assertFalse(is_greeting_message("hello world"))
        self.assertFalse(is_greeting_message("can you say hello"))

    def test_graph_short_circuits_greetings(self) -> None:
        config = SimpleNamespace(
            model_name="test-model",
            github_token="test-token",
            github_models_base_url="https://example.invalid",
            api_rate_limit_max_attempts=1,
            api_rate_limit_cooldown_seconds=0.0,
            confidence_threshold=0.5,
            max_retries=1,
        )

        with patch("pathlib.Path.write_text", autospec=True):
            graph = build_graph(config, _FailingRetriever(), cache=None)
            state = graph.invoke(initial_state("hello", original_query="hello"))

        self.assertEqual(state["query_type"], "greeting")
        self.assertEqual(state["final_answer"], "Hello. How can I help?")
        self.assertEqual(state["sources"], [])
        self.assertEqual(state["retry_count"], 0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
