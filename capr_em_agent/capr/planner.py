"""Plan-and-execute controller for complex tasks.

For a multi-step goal the planner first asks the model for an ordered plan, then
executes each step against the tool registry. If a step fails, the planner asks
the model to revise the remaining steps once. After all steps finish, the model
synthesises a final answer grounded in the collected observations.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

from capr.schemas import AgentResult, Plan, PlanStep, TaskStatus
from capr.tools import default_registry

_PLAN_SYSTEM = (
    "Return one JSON object of the form "
    '{"steps": [{"description": "...", "tool": "tool_name", '
    '"arguments": {}}]}. Use only the provided tool names. Decompose the goal '
    "into the minimum number of necessary, ordered steps."
)

_SYNTHESIS_SYSTEM = (
    "Synthesise a final answer from the supplied step observations. Ground "
    "every numeric claim in the observations and list the sources. Do not "
    "invent values."
)


class PlanningAgent:
    def __init__(
        self,
        llm: Any,
        registry: Any = default_registry,
        max_replans: int = 1,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.max_replans = int(max_replans)

    def run(self, goal: str) -> AgentResult:
        plan = self._make_plan(goal)
        observations, sources = self._execute(plan, goal)

        final = self._synthesise(goal, observations)
        return AgentResult(
            answer=final,
            sources=list(dict.fromkeys(sources)),
            tool_trace=observations,
            plan=plan,
        )

    def _make_plan(self, goal: str) -> Plan:
        messages = [
            {"role": "system", "content": _PLAN_SYSTEM},
            {"role": "user", "content": f"Goal: {goal}"},
        ]
        parsed = self.llm.complete_json(messages)
        return self._build_plan(goal, parsed.get("steps", []))

    def _build_plan(self, goal: str, raw_steps: List[Dict[str, Any]]) -> Plan:
        steps: List[PlanStep] = []
        valid_tools = set(self.registry.names())
        for index, item in enumerate(raw_steps):
            tool = item.get("tool")
            steps.append(
                PlanStep(
                    step_id=index,
                    description=str(item.get("description", "")),
                    tool=tool if tool in valid_tools else None,
                    arguments=item.get("arguments", {}) or {},
                )
            )
        return Plan(goal=goal, steps=steps)

    def _execute(
        self, plan: Plan, goal: str
    ) -> (List[Dict[str, Any]], List[str]):
        observations: List[Dict[str, Any]] = []
        sources: List[str] = []
        replans = 0

        for step in plan.steps:
            if step.tool is None:
                step.status = TaskStatus.FAILED
                step.result = {"error": "No valid tool assigned to this step."}
            else:
                self._run_step(step)

            observations.append(
                {
                    "step": step.description,
                    "tool": step.tool,
                    "result": step.result,
                }
            )
            if step.result and step.result.get("sources"):
                sources.extend(step.result["sources"])

            if step.status == TaskStatus.FAILED and replans < self.max_replans:
                replans += 1
                self._replan(plan, step, observations)

        return observations, sources

    def _run_step(self, step: PlanStep) -> None:
        step.status = TaskStatus.RUNNING
        try:
            result = self.registry.dispatch(step.tool, step.arguments)
            step.result = result
            step.status = TaskStatus.COMPLETED
        except Exception as exc:
            step.result = {"error": f"{type(exc).__name__}: {exc}"}
            step.status = TaskStatus.FAILED

    def _replan(
        self,
        plan: Plan,
        failed_step: PlanStep,
        observations: List[Dict[str, Any]],
    ) -> None:
        messages = [
            {"role": "system", "content": _PLAN_SYSTEM},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "goal": plan.goal,
                        "failed_step": failed_step.description,
                        "error": failed_step.result,
                        "observations": observations,
                    },
                    ensure_ascii=False,
                    default=str,
                ),
            },
        ]
        parsed = self.llm.complete_json(messages)
        revised = self._build_plan(plan.goal, parsed.get("steps", []))
        plan.steps.extend(revised.steps)
        plan.replanned = True

    def _synthesise(
        self, goal: str, observations: List[Dict[str, Any]]
    ) -> str:
        messages = [
            {"role": "system", "content": _SYNTHESIS_SYSTEM},
            {
                "role": "user",
                "content": json.dumps(
                    {"goal": goal, "observations": observations},
                    ensure_ascii=False,
                    default=str,
                ),
            },
        ]
        response = self.llm.complete(messages)
        return response.get("content") or ""
