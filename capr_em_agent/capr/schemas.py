"""Data structures shared across the autonomous agent framework.

These types describe the messages exchanged with the language model, the
observations returned by tools, the plans produced by the planner, and the
records persisted in long-term memory and the task journal.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ToolSpec:
    """Declaration of one tool: its execution target and JSON schema."""

    name: str
    description: str
    parameters: Dict[str, Any]
    function: Any = None

    def schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class Observation:
    """Result of a tool call, always JSON-serialisable and traceable."""

    tool: str
    success: bool
    data: Dict[str, Any]
    sources: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_message_content(self) -> str:
        import json

        payload: Dict[str, Any] = {"success": self.success, **self.data}
        if self.error:
            payload["error"] = self.error
        return json.dumps(payload, ensure_ascii=False, default=str)


@dataclass
class PlanStep:
    """One step in an execution plan."""

    step_id: int
    description: str
    tool: Optional[str] = None
    arguments: Dict[str, Any] = field(default_factory=dict)
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[Dict[str, Any]] = None


@dataclass
class Plan:
    """Ordered plan produced for a complex task."""

    goal: str
    steps: List[PlanStep] = field(default_factory=list)
    replanned: bool = False

    def pending_steps(self) -> List[PlanStep]:
        return [s for s in self.steps if s.status in (TaskStatus.PENDING, TaskStatus.RUNNING)]


@dataclass
class TaskRecord:
    """Long-running background task tracked by the journal."""

    task_id: str
    kind: str
    status: TaskStatus
    arguments: Dict[str, Any]
    created_at: str
    updated_at: str
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    progress: List[str] = field(default_factory=list)


@dataclass
class MoleculeView:
    """A molecule that can be rendered in the chat interface.

    The SMILES is resolved and validated upstream; ``properties`` carries the
    predicted or design metrics associated with this structure.
    """

    smiles: str
    label: Optional[str] = None
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    """Final outcome returned to the caller."""

    answer: str
    sources: List[str] = field(default_factory=list)
    tool_trace: List[Dict[str, Any]] = field(default_factory=list)
    plan: Optional[Plan] = None
    molecules: List[MoleculeView] = field(default_factory=list)
