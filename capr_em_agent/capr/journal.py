"""Background task journal for long-running operations.

Molecule design and feedback experiments can take several minutes, so they are
submitted to a worker thread rather than blocking the agent loop. The journal
assigns an identifier, tracks status and progress, and exposes the result for
polling. Task records are also written to the outputs directory for inspection.
"""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from capr.schemas import TaskRecord, TaskStatus
from capr_core.paths import OUTPUTS_DIR, ensure_runtime_dirs


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class TaskJournal:
    def __init__(self, records_dir: Optional[Any] = None) -> None:
        ensure_runtime_dirs()
        self.records_dir = records_dir or (OUTPUTS_DIR / "tasks")
        self.records_dir.mkdir(parents=True, exist_ok=True)
        self._records: Dict[str, TaskRecord] = {}
        self._lock = threading.Lock()

    def submit(
        self,
        kind: str,
        arguments: Dict[str, Any],
        runner: Callable[[Dict[str, Any], Callable[[str], None]], Dict[str, Any]],
    ) -> str:
        task_id = uuid.uuid4().hex[:12]
        now = _timestamp()
        record = TaskRecord(
            task_id=task_id,
            kind=kind,
            status=TaskStatus.PENDING,
            arguments=arguments,
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._records[task_id] = record
        self._persist(record)

        worker = threading.Thread(
            target=self._run,
            args=(task_id, runner),
            daemon=True,
        )
        worker.start()
        return task_id

    def _run(self, task_id: str, runner: Callable[..., Dict[str, Any]]) -> None:
        record = self._records[task_id]
        record.status = TaskStatus.RUNNING
        record.updated_at = _timestamp()
        self._persist(record)
        try:
            result = runner(record.arguments, self._progress(task_id))
            record.result = result
            record.status = TaskStatus.COMPLETED
        except Exception as exc:  # the failure is recorded, not raised
            record.error = f"{type(exc).__name__}: {exc}"
            record.status = TaskStatus.FAILED
        record.updated_at = _timestamp()
        self._persist(record)

    def _progress(self, task_id: str) -> Callable[[str], None]:
        def note(message: str) -> None:
            record = self._records[task_id]
            record.progress.append(message)
            record.updated_at = _timestamp()
        return note

    def get_status(self, task_id: str) -> Optional[TaskRecord]:
        return self._records.get(task_id)

    def list_tasks(self) -> List[TaskRecord]:
        return list(self._records.values())

    def _persist(self, record: TaskRecord) -> None:
        path = self.records_dir / f"{record.task_id}.json"
        path.write_text(
            json.dumps(_as_dict(record), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )


def _as_dict(record: TaskRecord) -> Dict[str, Any]:
    return {
        "task_id": record.task_id,
        "kind": record.kind,
        "status": record.status.value,
        "arguments": record.arguments,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
        "result": record.result,
        "error": record.error,
        "progress": record.progress,
    }
