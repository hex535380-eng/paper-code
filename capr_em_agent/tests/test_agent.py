"""Offline unit tests for the autonomous agent framework.

The language model is replaced by a controlled mock so the agent loop, tool
dispatch, memory and reflection can be exercised without network access,
credentials or model training.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from capr.agent import AutonomousAgent  # noqa: E402
from capr.memory import LongTermMemory  # noqa: E402
from capr.reflection import ReflectionPolicy  # noqa: E402
from capr.tools import build_registry  # noqa: E402
from capr.molecules import resolve_molecule_name  # noqa: E402


class _MockLLM:
    """Scripted language model: a tool call first, then a final answer."""

    def __init__(self, tool_response=None):
        self.available = True
        self._tool_response = tool_response or {"success": True, "sources": ["paper.pdf"]}
        self._calls = 0

    def complete(self, messages, tools=None, **kwargs):
        self._calls += 1
        if self._calls == 1:
            return {
                "content": None,
                "reasoning": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "name": "search_literature",
                        "arguments": {"query": "TNT detonation velocity"},
                    }
                ],
                "raw_message": mock.MagicMock(),
            }
        return {
            "content": "Final answer grounded in the tool observation.",
            "reasoning": None,
            "tool_calls": [],
            "raw_message": mock.MagicMock(),
        }

    def complete_json(self, messages, **kwargs):
        return {"query": "broader search"}


class AgentLoopTests(unittest.TestCase):
    def setUp(self):
        self.registry = build_registry()

        def fake_dispatch(name, arguments):
            return {"hits": [{"score": 0.8, "source": "paper.pdf"}], "sources": ["paper.pdf"]}

        self.registry.dispatch = mock.MagicMock(side_effect=fake_dispatch)

    def test_loop_returns_final_answer(self):
        agent = AutonomousAgent(
            _MockLLM(),
            registry=self.registry,
            reflection=ReflectionPolicy(),
        )
        result = agent.run("Find evidence about TNT")
        self.assertTrue(result.answer.startswith("Final answer"))
        self.assertIn("paper.pdf", result.sources)
        self.assertEqual(len(result.tool_trace), 1)

    def test_tool_error_is_observed_not_raised(self):
        def failing_dispatch(name, arguments):
            raise RuntimeError("tool failure")

        self.registry.dispatch = mock.MagicMock(side_effect=failing_dispatch)
        llm = _MockLLM()
        agent = AutonomousAgent(llm, registry=self.registry)
        result = agent.run("Trigger a failing tool")
        self.assertEqual(result.tool_trace[0]["error"], "RuntimeError: tool failure")


class RegistryTests(unittest.TestCase):
    def test_tools_registered(self):
        registry = build_registry()
        self.assertIn("predict_properties", registry.names())
        self.assertEqual(len(registry.schemas()), len(registry.names()))


class MoleculeNameTests(unittest.TestCase):
    def test_known_names_resolve(self):
        self.assertIsNotNone(resolve_molecule_name("predict TNT now"))
        self.assertIsNotNone(resolve_molecule_name("CL-20 performance"))

    def test_unknown_name_returns_none(self):
        self.assertIsNone(resolve_molecule_name("an undefined compound xyz"))


class ReflectionTests(unittest.TestCase):
    def test_weak_evidence_detection(self):
        policy = ReflectionPolicy()
        self.assertTrue(policy.is_weak_evidence({"hits": []}))
        self.assertFalse(
            policy.is_weak_evidence({"hits": [{"score": 0.8}]})
        )

    def test_retry_budget(self):
        policy = ReflectionPolicy(max_retries=1)
        self.assertTrue(policy.should_retry("web_search", "connection timeout", 0))
        self.assertFalse(policy.should_retry("web_search", "connection timeout", 1))


class LongTermMemoryTests(unittest.TestCase):
    def test_store_and_recall(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = LongTermMemory(Path(tmp) / "memory.sqlite")
            memory.store("preference", "design goal", "Balanced preference")
            recalled = memory.recall("Balanced")
            self.assertEqual(len(recalled), 1)
            memory.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
