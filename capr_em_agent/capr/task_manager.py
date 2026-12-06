"""Background design-task manager with live progress and cancellation.

A design request is queued and executed on a worker thread. Neural generators
(rnn/vae/transformer) stream their per-batch events through a RunJournal,
while template and hybrid runs report coarse stage events. Subscribers receive
the same events over server-sent events, and the final candidates are cached
for the browser to fetch once the run reaches a terminal state.
"""
from __future__ import annotations

import queue
import threading
import traceback
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from capr_core.agent_core import AgentConfig, SimpleCAPRAgent
from capr_core.run_journal import RunJournal, Cancelled

NEURAL_METHODS = {"rnn", "vae", "transformer"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _StreamingJournal(RunJournal):
    """RunJournal that mirrors every event to in-process SSE subscribers."""

    def __init__(self, task_id, root, cfg, question, manager):
        super().__init__(task_id, root, cfg, question)
        self._manager = manager

    def event(self, phase, **fields):
        super().event(phase, **fields)
        self._manager._broadcast(self.task_id, {"type": "event", "phase": phase, **fields})


class DesignTaskManager:
    def __init__(self, output_root: Path):
        self.output_root = Path(output_root)
        self.journal_root = self.output_root / "tasks"
        self.runs_root = self.output_root / "design_runs"
        self.journal_root.mkdir(parents=True, exist_ok=True)
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._subscribers: Dict[str, List[queue.Queue]] = {}

    # ------------------------------------------------------------------ submit
    def submit(self, cfg: AgentConfig, question: str = "", source: str = "studio",
               on_complete: Optional[Any] = None) -> str:
        task_id = uuid.uuid4().hex
        with self._lock:
            self._tasks[task_id] = {
                "task_id": task_id,
                "status": "queued",
                "phase": "queued",
                "source": source,
                "question": question,
                "created_at": _now(),
                "config": asdict(cfg),
                "candidates": None,
                "meta": None,
                "error": None,
                "on_complete": on_complete,
            }
            self._subscribers[task_id] = []
        worker = threading.Thread(
            target=self._run, args=(task_id, cfg, question), daemon=True,
            name=f"design-{task_id[:8]}",
        )
        worker.start()
        return task_id

    # ------------------------------------------------------------------- worker
    def _run(self, task_id: str, cfg: AgentConfig, question: str):
        journal = _StreamingJournal(task_id, self.journal_root, asdict(cfg), question, self)
        output_dir = self.runs_root / task_id
        try:
            self._set(task_id, status="running")
            if cfg.generation_method in NEURAL_METHODS:
                from capr_core.integrated_multigen import run_selected
                df, _track, meta = run_selected(cfg, output_dir, journal=journal)
            else:
                journal.event("initializing", status="running",
                              generator=cfg.generation_method)
                df = SimpleCAPRAgent(cfg, output_dir=output_dir).run()
                journal.event("ranking", status="running", molecules=len(df))
                meta = {"mode": cfg.generation_method, "returned": len(df)}
            candidates = self._df_to_candidates(df)
            self._finish(task_id, candidates, meta)
            journal.event("completed", status="complete",
                          feasible=len(candidates))
        except Cancelled:
            self._set(task_id, status="cancelled", phase="cancelled")
            self._broadcast(task_id, {"type": "cancelled"})
        except Exception as exc:  # surface the real reason to the console
            traceback.print_exc()
            self._set(task_id, status="failed", phase="failed", error=str(exc))
            self._broadcast(task_id, {"type": "failed", "error": str(exc)})

    def _finish(self, task_id, candidates, meta):
        self._set(task_id, status="complete", phase="completed",
                  candidates=candidates, meta=meta)
        self._broadcast(task_id, {
            "type": "complete",
            "n": len(candidates),
            "meta": meta,
        })
        callback = (self.get(task_id) or {}).get("on_complete")
        if callable(callback):
            try:
                callback(task_id, candidates, meta)
            except Exception:
                traceback.print_exc()

    # ----------------------------------------------------------------- queries
    def get(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            task = self._tasks.get(task_id)
            return dict(task) if task else None

    def get_result(self, task_id: str) -> Optional[List[Dict[str, Any]]]:
        with self._lock:
            task = self._tasks.get(task_id)
            return list(task["candidates"]) if task and task["candidates"] else None

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task or task["status"] not in {"queued", "running"}:
                return False
        journal_path = self.journal_root / task_id / "cancel.request"
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        journal_path.touch()
        self._broadcast(task_id, {"type": "cancel_requested"})
        return True

    # ------------------------------------------------------------- subscribers
    def subscribe(self, task_id: str) -> Optional[queue.Queue]:
        with self._lock:
            if task_id not in self._subscribers:
                return None
            q: queue.Queue = queue.Queue(maxsize=1000)
            self._subscribers[task_id].append(q)
            return q

    def unsubscribe(self, task_id: str, q: queue.Queue):
        with self._lock:
            subs = self._subscribers.get(task_id)
            if subs and q in subs:
                subs.remove(q)

    def _broadcast(self, task_id: str, payload: Dict[str, Any]):
        with self._lock:
            subs = list(self._subscribers.get(task_id, []))
        for q in subs:
            try:
                q.put_nowait(payload)
            except queue.Full:
                pass

    def _set(self, task_id: str, **changes):
        with self._lock:
            task = self._tasks.get(task_id)
            if task is not None:
                task.update(changes)

    # ------------------------------------------------------------- formatting
    @staticmethod
    def _num(value) -> Optional[float]:
        try:
            out = float(value)
            return out if out == out else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _pick(row, names):
        for name in names:
            if name in row.index:
                value = row[name]
                if value is not None and not (isinstance(value, float) and value != value):
                    return value
        return None

    def _df_to_candidates(self, df) -> List[Dict[str, Any]]:
        rows = []
        for _, row in df.iterrows():
            smiles = self._pick(row, ("SMILES", "canonical_smiles"))
            if smiles is None or not str(smiles):
                continue
            rows.append({
                "smiles": str(smiles),
                "dv": self._num(self._pick(row, ("Dv", "Dv_pred"))),
                "tdec": self._num(self._pick(row, ("Tdec", "Tdec_pred"))),
                "sa": self._num(self._pick(row, ("SAScore",))),
                "mw": self._num(self._pick(row, ("MolWt",))),
                "score": self._num(self._pick(row, ("capr_score", "CAPR_score", "CAPR"))),
                "feasible": bool(self._pick(row, ("is_feasible",)) or False),
                "source": str(self._pick(row, ("source",)) or "design"),
            })
        return rows
