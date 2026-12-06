"""Offline tests for multi-turn chat and the browser interface.

No network access or real credentials are used. The language model is scripted
to return direct answers, and a dummy key lets the Flask application be built
for route testing. Multi-conversation and reasoning behaviour is exercised
against a temporary output directory so the project tree stays clean.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from capr.agent import AutonomousAgent, ChatSession  # noqa: E402
from capr.tools import build_registry  # noqa: E402


class _DirectAnswerLLM:
    """Returns a final answer on every call and records context size."""

    def __init__(self):
        self.available = True
        self.seen_lengths = []

    def complete(self, messages, tools=None, **kwargs):
        self.seen_lengths.append(len(messages))
        return {
            "content": "Scripted answer.",
            "reasoning": None,
            "tool_calls": [],
            "raw_message": {"role": "assistant", "content": "Scripted answer."},
        }


class ChatSessionTests(unittest.TestCase):
    def test_context_is_retained_across_turns(self):
        llm = _DirectAnswerLLM()
        agent = AutonomousAgent(llm, registry=build_registry())
        session = ChatSession(agent)

        session.send("First question")
        session.send("Second question")

        self.assertEqual(len(llm.seen_lengths), 2)
        # The second turn sees a longer message list because the first turn is
        # retained in the shared working memory.
        self.assertGreater(llm.seen_lengths[1], llm.seen_lengths[0])

    def test_reset_restores_fresh_context(self):
        llm = _DirectAnswerLLM()
        agent = AutonomousAgent(llm, registry=build_registry())
        session = ChatSession(agent)

        session.send("First question")
        self.assertGreater(len(session.memory.messages), 1)

        session.reset()
        self.assertEqual(len(session.memory.messages), 1)
        self.assertEqual(session.memory.messages[0]["role"], "system")


class WebChatRouteTests(unittest.TestCase):
    def setUp(self):
        os.environ["DEEPSEEK_API_KEY"] = "dummy-test-key"
        spec = importlib.util.spec_from_file_location(
            "web_chat", PROJECT_ROOT / "scripts" / "web_chat.py"
        )
        self.web_chat = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.web_chat)
        self._tmp = tempfile.TemporaryDirectory()
        self.web_chat.OUTPUT_DIR = Path(self._tmp.name)
        self.client = self.web_chat.create_app().test_client()

    def tearDown(self):
        self._tmp.cleanup()

    def test_landing_renders(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Enter Console", response.data)

    def test_console_renders(self):
        response = self.client.get("/console")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"CAPR-EM Console", response.data)

    def test_reset_endpoint(self):
        response = self.client.post("/api/reset")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"status": "ok"})

    def test_status_endpoint(self):
        response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        for section in ("llm", "literature", "models", "memory"):
            self.assertIn(section, data)
        self.assertIn("papers", data["literature"])
        self.assertIn("property", data["models"])
        self.assertIn("facts", data["memory"])

    def _create_conversation(self, title="New chat"):
        response = self.client.post(
            "/api/conversations", json={"title": title}
        )
        self.assertEqual(response.status_code, 200)
        return response.get_json()

    def test_empty_message_rejected(self):
        conv = self._create_conversation()
        response = self.client.get(
            "/api/conversations/" + conv["id"] + "/run?message="
        )
        self.assertEqual(response.status_code, 400)

    def test_run_unknown_conversation_returns_404(self):
        response = self.client.get(
            "/api/conversations/missing/run?message=hello"
        )
        self.assertEqual(response.status_code, 404)

    def test_conversation_crud_and_pin_ordering(self):
        # Starts empty.
        self.assertEqual(self.client.get("/api/conversations").get_json(), [])

        first = self._create_conversation("First")
        second = self._create_conversation("Second")

        listing = self.client.get("/api/conversations").get_json()
        # Created within the same second, so assert membership rather than a
        # timestamp-dependent order; pinning order is checked deterministically
        # below.
        self.assertEqual(
            sorted(m["id"] for m in listing),
            sorted([first["id"], second["id"]]),
        )
        self.assertFalse(any(m["pinned"] for m in listing))

        # Detail retrieval.
        detail = self.client.get(
            "/api/conversations/" + first["id"]
        ).get_json()
        self.assertEqual(detail["title"], "First")
        self.assertEqual(detail["messages"], [])

        # Pinning floats the older chat to the top.
        pin = self.client.post(
            "/api/conversations/" + first["id"] + "/pin"
        )
        self.assertTrue(pin.get_json()["pinned"])
        listing = self.client.get("/api/conversations").get_json()
        self.assertEqual([m["id"] for m in listing], [first["id"], second["id"]])

        # Rename.
        renamed = self.client.post(
            "/api/conversations/" + first["id"] + "/rename",
            json={"title": "Renamed"},
        )
        self.assertEqual(renamed.get_json()["title"], "Renamed")

        # Unknown detail and delete behaviour.
        self.assertEqual(
            self.client.get("/api/conversations/nope").status_code, 404
        )
        deleted = self.client.delete(
            "/api/conversations/" + second["id"]
        )
        self.assertEqual(deleted.status_code, 200)
        listing = self.client.get("/api/conversations").get_json()
        self.assertEqual([m["id"] for m in listing], [first["id"]])

    def test_mol_image_renders_png(self):
        response = self.client.get("/mol_image?smiles=c1ccccc1")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "image/png")
        self.assertTrue(response.data.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_mol_image_invalid_uses_placeholder(self):
        response = self.client.get("/mol_image?smiles=not_valid")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "image/png")

    def test_mol_image_requires_smiles(self):
        response = self.client.get("/mol_image")
        self.assertEqual(response.status_code, 400)

    def test_mol3d_returns_mol_block(self):
        response = self.client.get("/mol3d?smiles=c1ccccc1")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"M  END", response.data)

    def test_mol3d_requires_smiles(self):
        response = self.client.get("/mol3d")
        self.assertEqual(response.status_code, 400)


class ConversationStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        from capr.conversation_store import ConversationStore

        self.store = ConversationStore(
            Path(self._tmp.name) / "conversations.sqlite"
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_state_round_trip_and_persistence(self):
        conv = self.store.create("Chat")
        messages = [{"role": "user", "ts": "09:00", "text": "hi"}]
        wire = [{"role": "user", "content": "hi"}]
        self.store.save_state(conv["id"], messages, wire, title="Titled")

        reloaded = self.store.get(conv["id"])
        self.assertEqual(reloaded["messages"], messages)
        self.assertEqual(reloaded["wire"], wire)
        self.assertEqual(reloaded["title"], "Titled")

    def test_pinned_sorts_first(self):
        older = self.store.create("Older")
        newer = self.store.create("Newer")
        self.store.set_pinned(older["id"], True)

        ids = [m["id"] for m in self.store.list_meta()]
        self.assertEqual(ids, [older["id"], newer["id"]])

    def test_delete_unknown_returns_false(self):
        self.assertFalse(self.store.delete("absent"))


class AgentReasoningEventTests(unittest.TestCase):
    def test_direct_answer_emits_step_and_final(self):
        events = []
        llm = _DirectAnswerLLM()
        agent = AutonomousAgent(llm, registry=build_registry(), max_steps=4)
        session = ChatSession(agent)

        session.send("A question", event_cb=events.append)

        kinds = [e["type"] for e in events]
        self.assertEqual(kinds[0], "step")
        self.assertIn("final", kinds)
        final = next(e for e in events if e["type"] == "final")
        self.assertEqual(final["answer"], "Scripted answer.")

    def test_tool_call_emits_call_and_result(self):
        class _FakeRegistry:
            def schemas(self):
                return []

            def dispatch(self, name, arguments):
                return {"resolved": True, "sources": ["reference 1"]}

        tool_call = {
            "id": "call_1",
            "name": "predict_properties",
            "arguments": {"SMILES": "C"},
        }

        class _OneToolLLM:
            def __init__(self):
                self.calls = 0

            def complete(self, messages, tools=None, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return {
                        "content": None,
                        "reasoning": None,
                        "tool_calls": [tool_call],
                        "raw_message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [tool_call],
                        },
                    }
                return {
                    "content": "Done.",
                    "reasoning": None,
                    "tool_calls": [],
                    "raw_message": {"role": "assistant", "content": "Done."},
                }

        events = []
        agent = AutonomousAgent(
            _OneToolLLM(), registry=_FakeRegistry(), max_steps=4
        )
        ChatSession(agent).send("Run it", event_cb=events.append)

        call_event = next(e for e in events if e["type"] == "tool_call")
        result_event = next(e for e in events if e["type"] == "tool_result")
        self.assertEqual(call_event["name"], "predict_properties")
        self.assertEqual(call_event["arguments"], {"SMILES": "C"})
        self.assertTrue(result_event["success"])
        self.assertIn("reference 1", result_event["summary"])


class MoleculeExtractionTests(unittest.TestCase):
    def test_extract_from_prediction(self):
        from capr.agent import extract_molecules

        content = json.dumps(
            {"resolved": True, "SMILES": "C", "Dv": 6900.0, "Tdec": 250.3}
        )
        views = extract_molecules("predict_properties", content)
        self.assertEqual(len(views), 1)
        self.assertEqual(views[0].smiles, "C")
        self.assertEqual(views[0].properties["Dv"], 6900.0)

    def test_extract_candidates_from_task_status(self):
        from capr.agent import extract_molecules

        content = json.dumps(
            {
                "status": "completed",
                "result": {
                    "candidates": [
                        {"SMILES": "CCO", "Dv": 8000},
                        {"SMILES": "CCN", "Dv": 8100},
                    ]
                },
            }
        )
        views = extract_molecules("get_task_status", content)
        self.assertEqual([v.smiles for v in views], ["CCO", "CCN"])
        self.assertEqual(views[0].label, "Candidate 1")

    def test_ignore_unrelated_tool(self):
        from capr.agent import extract_molecules

        self.assertEqual(extract_molecules("web_search", json.dumps({})), [])
        self.assertEqual(extract_molecules("predict_properties", "not json"), [])


class LiteratureIndexContractTests(unittest.TestCase):
    def test_is_loaded_is_boolean(self):
        from capr_core.literature_rag import LiteratureIndex

        index = LiteratureIndex()
        self.assertIsInstance(index.is_loaded, bool)

    def test_build_accepts_no_force_argument(self):
        import inspect

        from capr_core.literature_rag import LiteratureIndex

        signature = inspect.signature(LiteratureIndex.build)
        self.assertEqual(list(signature.parameters), ["self"])


if __name__ == "__main__":
    unittest.main()
