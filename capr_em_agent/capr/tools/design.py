"""Molecule design tool with asynchronous execution and status polling."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional

from capr.journal import TaskJournal
from capr_core.agent_core import AgentConfig, SimpleCAPRAgent
from capr_core.paths import OUTPUTS_DIR

NEURAL_METHODS = {"rnn", "vae", "transformer"}

# One shared journal for the process.
_journal = TaskJournal()


def _json_safe(value: Any) -> Any:
    """Convert numpy and non-finite values into JSON-serialisable types."""
    if value is None:
        return None
    if isinstance(value, (str, bool)):
        return value
    if isinstance(value, (int,)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        return _json_safe(value.item())
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _run_design(
    arguments: Dict[str, Any], progress: Callable[[str], None]
) -> Dict[str, Any]:
    progress("Building agent configuration")
    cfg = AgentConfig(
        required_n=int(arguments["required_n"]),
        generation_method=arguments.get("generation_method", "rnn"),
        preference_mode=arguments.get("preference_mode", "Balanced"),
        dv_min=arguments.get("dv_min"),
        tdec_min=arguments.get("tdec_min"),
        sascore_max=arguments.get("sascore_max"),
        max_rounds=int(arguments.get("max_rounds", 6)),
        feedback_training=bool(arguments.get("feedback_training", False)),
    )
    progress("Running candidate generation and CAPR ranking")
    if cfg.generation_method in NEURAL_METHODS:
        from capr_core.integrated_multigen import run_selected
        df, _track, _meta = run_selected(cfg, OUTPUTS_DIR)
    else:
        df = SimpleCAPRAgent(cfg).run()
    records = df.to_dict(orient="records")
    return {
        "n_candidates": int(len(df)),
        "candidates": _json_safe(records),
    }


def design_molecules(
    required_n: int,
    generation_method: str = "rnn",
    preference_mode: str = "Balanced",
    dv_min: Optional[float] = 8500.0,
    tdec_min: Optional[float] = 200.0,
    sascore_max: Optional[float] = 7.0,
    max_rounds: int = 6,
    feedback_training: bool = False,
) -> Dict[str, Any]:
    """Submit a design task and return its identifier for later polling."""
    arguments = {
        "required_n": int(required_n),
        "generation_method": generation_method,
        "preference_mode": preference_mode,
        "dv_min": dv_min,
        "tdec_min": tdec_min,
        "sascore_max": sascore_max,
        "max_rounds": int(max_rounds),
        "feedback_training": bool(feedback_training),
    }
    task_id = _journal.submit("design", arguments, _run_design)
    return {
        "task_id": task_id,
        "status": "submitted",
        "message": "Design task started. Use get_task_status with this task_id.",
    }


def get_task_status(task_id: str) -> Dict[str, Any]:
    """Return the current status and result of a background task."""
    record = _journal.get_status(task_id)
    if record is None:
        return {"task_id": task_id, "found": False}
    return {
        "task_id": record.task_id,
        "found": True,
        "status": record.status.value,
        "progress": record.progress,
        "result": _json_safe(record.result),
        "error": record.error,
    }


DESIGN_PARAMETERS: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "required_n": {"type": "integer", "description": "Number of molecules to design"},
        "generation_method": {
            "type": "string",
            "enum": ["rnn", "vae", "transformer", "template", "hybrid"],
            "default": "rnn",
        },
        "preference_mode": {
            "type": "string",
            "enum": ["Dv_preferred", "Balanced", "Tdec_preferred"],
            "default": "Balanced",
        },
        "dv_min": {"type": ["number", "null"], "default": 8500.0},
        "tdec_min": {"type": ["number", "null"], "default": 200.0},
        "sascore_max": {"type": ["number", "null"], "default": 7.0},
        "max_rounds": {"type": "integer", "default": 6},
        "feedback_training": {"type": "boolean", "default": False},
    },
    "required": ["required_n"],
}

STATUS_PARAMETERS: Dict[str, Any] = {
    "type": "object",
    "properties": {"task_id": {"type": "string"}},
    "required": ["task_id"],
}


def register(registry: Any) -> None:
    registry.register(
        name="design_molecules",
        description=(
            "Design feasible energetic molecules under hard constraints and a "
            "preference mode. Runs in the background and returns a task_id."
        ),
        parameters=DESIGN_PARAMETERS,
        function=design_molecules,
    )
    registry.register(
        name="get_task_status",
        description="Poll the status and retrieve the result of a background task.",
        parameters=STATUS_PARAMETERS,
        function=get_task_status,
    )
