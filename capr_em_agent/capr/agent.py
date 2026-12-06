"""Autonomous agent loop.

The agent receives a question, then repeatedly asks the language model whether
to call a tool or provide a final answer. Tool observations are fed back into
the conversation, failures trigger bounded reflection and retry, and every
numeric claim is grounded in a tool result. This module implements the first
two capability stages: autonomous tool selection with working memory, plus
long-term memory and self-correction.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from capr.memory import LongTermMemory, WorkingMemory
from capr.reflection import ReflectionPolicy
from capr.schemas import AgentResult, MoleculeView
from capr.tools import default_registry

SYSTEM_PROMPT = (
    "You are an autonomous research assistant for energetic-material design. "
    "Use the supplied tools to gather evidence and run computations. You may "
    "call several tools across multiple steps. Ground every numeric claim in a "
    "tool output, never invent values, and name the returned sources. If a tool "
    "fails or returns weak evidence, adjust the arguments or switch tools. "
    "When the goal is met, answer directly without further tool calls."
)


class AutonomousAgent:
    def __init__(
        self,
        llm: Any,
        registry: Any = default_registry,
        reflection: Optional[ReflectionPolicy] = None,
        long_term_memory: Optional[LongTermMemory] = None,
        max_steps: int = 8,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.reflection = reflection or ReflectionPolicy()
        self.long_term_memory = long_term_memory
        self.max_steps = int(max_steps)

    def run(self, question: str) -> AgentResult:
        """Run a single, self-contained turn with a fresh working memory."""
        memory = WorkingMemory(SYSTEM_PROMPT)
        return self.run_turn(question, memory)

    def run_turn(
        self,
        question: str,
        memory: WorkingMemory,
        event_cb: Optional[Any] = None,
    ) -> AgentResult:
        """Run one turn against a supplied working memory.

        Reusing the same ``memory`` across turns produces a multi-turn
        conversation: prior questions, tool calls and observations remain
        visible to the model. Per-turn reflection counters are reset. When an
        ``event_cb`` is supplied, reasoning, tool and final-answer events are
        emitted as the turn progresses.
        """
        memory.add({"role": "user", "content": question})

        def emit(event: Dict[str, Any]):
            if event_cb is None:
                return
            try:
                event_cb(event)
            except Exception:
                pass

        tool_trace: List[Dict[str, Any]] = []
        sources: List[str] = []
        query_attempts: Dict[str, int] = {}
        molecules: List[MoleculeView] = []

        for step in range(self.max_steps):
            emit({"type": "step", "step": step + 1})
            response = self.llm.complete(
                memory.recent(), tools=self.registry.schemas()
            )
            memory.add(response["raw_message"])

            if response.get("reasoning"):
                emit({"type": "reasoning", "text": response["reasoning"]})

            tool_calls = response["tool_calls"]
            if not tool_calls:
                answer = response["content"] or ""
                self._remember(question, answer)
                emit({"type": "final", "answer": answer})
                return AgentResult(
                    answer=answer,
                    sources=list(dict.fromkeys(sources)),
                    tool_trace=tool_trace,
                    molecules=molecules,
                )

            for call in tool_calls:
                emit({
                    "type": "tool_call",
                    "name": call["name"],
                    "arguments": call["arguments"],
                })
                observation = self._execute(call, query_attempts)
                tool_trace.append(
                    {"tool": call["name"], "arguments": call["arguments"], **observation}
                )
                sources.extend(observation.get("sources", []))
                self._collect_molecules(call["name"], observation, molecules)
                emit({
                    "type": "tool_result",
                    "name": call["name"],
                    "success": observation["error"] is None,
                    "summary": self._summarise(observation),
                })

                # Reflect on weak literature evidence and retry once with a
                # rewritten query.
                if call["name"] == "search_literature":
                    rewritten = self._maybe_rewrite(
                        call["arguments"], observation, query_attempts
                    )
                    if rewritten is not None:
                        retry_call = {
                            "id": call["id"],
                            "name": "search_literature",
                            "arguments": {"query": rewritten},
                        }
                        retry_observation = self._execute(retry_call, query_attempts)
                        tool_trace.append(
                            {"tool": "search_literature", "arguments": retry_call["arguments"],
                             **retry_observation}
                        )
                        sources.extend(retry_observation.get("sources", []))
                        self._collect_molecules(
                            "search_literature", retry_observation, molecules
                        )
                        memory.add(
                            {
                                "role": "tool",
                                "tool_call_id": call["id"],
                                "content": retry_observation["content"],
                            }
                        )
                        continue

                memory.add(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": observation["content"],
                    }
                )

        answer = "The step budget was reached before the task could be completed."
        emit({"type": "final", "answer": answer})
        return AgentResult(
            answer=answer,
            sources=list(dict.fromkeys(sources)),
            tool_trace=tool_trace,
            molecules=molecules,
        )

    @staticmethod
    def _summarise(observation: Dict[str, Any]) -> str:
        content = observation.get("content") or ""
        return content[:180] + "..." if len(content) > 180 else content

    def _execute(self, call: Dict[str, Any], attempts: Dict[str, int]) -> Dict[str, Any]:
        name = call["name"]
        arguments = call["arguments"]
        try:
            if "_invalid_arguments" in arguments:
                raise ValueError("The model returned malformed tool arguments.")
            data = self.registry.dispatch(name, arguments)
            content = {"success": True, **data}
            return {
                "content": _dump(content),
                "sources": data.get("sources", []),
                "error": None,
            }
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            return {
                "content": _dump({"success": False, "error": error}),
                "sources": [],
                "error": error,
            }

    def _collect_molecules(
        self,
        tool_name: str,
        observation: Dict[str, Any],
        molecules: List[MoleculeView],
    ) -> None:
        for view in extract_molecules(tool_name, observation.get("content", "")):
            existing = next(
                (m for m in molecules if m.smiles == view.smiles), None
            )
            if existing is None:
                molecules.append(view)
            elif view.properties:
                existing.properties.update(view.properties)

    def _maybe_rewrite(
        self,
        arguments: Dict[str, Any],
        observation: Dict[str, Any],
        attempts: Dict[str, int],
    ) -> Optional[str]:
        import json

        try:
            payload = json.loads(observation["content"])
        except json.JSONDecodeError:
            return None
        original = arguments.get("query", "")
        count = attempts.get(original, 0)
        if count >= 1 or not self.reflection.is_weak_evidence(payload):
            return None
        attempts[original] = count + 1
        return self.reflection.rewrite_query(
            self.llm, original, "Sparse or low-scoring local evidence."
        )

    def _remember(self, question: str, answer: str) -> None:
        if self.long_term_memory is None:
            return
        self.long_term_memory.store(
            category="conversation",
            subject=question[:120],
            content=answer,
        )


class ChatSession:
    """Stateful multi-turn conversation.

    A single :class:`WorkingMemory` is retained across turns, so follow-up
    questions can refer to earlier molecules, results and sources. Long-term
    memory is still written through the underlying agent after each answer.
    """

    def __init__(self, agent: "AutonomousAgent") -> None:
        self.agent = agent
        self.memory = WorkingMemory(SYSTEM_PROMPT)

    def send(self, question: str, event_cb: Optional[Any] = None) -> AgentResult:
        return self.agent.run_turn(question, self.memory, event_cb=event_cb)

    def reset(self) -> None:
        self.memory = WorkingMemory(SYSTEM_PROMPT)


def _dump(payload: Dict[str, Any]) -> str:
    import json

    return json.dumps(payload, ensure_ascii=False, default=str)


_MOLECULE_PROPERTY_KEYS = ("Dv", "Tdec", "SAScore", "MolWt", "CAPR")


def _select_properties(record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: record[key]
        for key in _MOLECULE_PROPERTY_KEYS
        if key in record and record[key] is not None
    }


def extract_molecules(tool_name: str, content: str) -> List[MoleculeView]:
    """Parse a tool observation and return renderable molecule views."""
    import json

    try:
        payload = json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return []

    views: List[MoleculeView] = []

    if tool_name == "predict_properties" and payload.get("resolved"):
        smiles = payload.get("SMILES")
        if smiles:
            views.append(
                MoleculeView(
                    smiles=str(smiles),
                    label=payload.get("name"),
                    properties=_select_properties(payload),
                )
            )

    if tool_name == "get_task_status":
        result = payload.get("result") or {}
        candidates = result.get("candidates") or []
        for index, record in enumerate(candidates):
            smiles = record.get("SMILES")
            if not smiles:
                continue
            views.append(
                MoleculeView(
                    smiles=str(smiles),
                    label=f"Candidate {index + 1}",
                    properties=_select_properties(record),
                )
            )

    return views
