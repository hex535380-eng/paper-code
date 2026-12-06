"""Working and long-term memory for the autonomous agent.

WorkingMemory holds the current conversation and tool trajectory. LongTermMemory
persists facts, preferences, molecules and task summaries in a local SQLite
database so they can be recalled across sessions. Retrieval is keyword based and
returns only records stored locally; no values are invented on a miss.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from capr_core.paths import LONG_TERM_MEMORY_PATH, ensure_runtime_dirs


class WorkingMemory:
    """Short-term memory: the ordered message list for one conversation."""

    def __init__(self, system_prompt: str) -> None:
        self.messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt}
        ]

    def add(self, message: Dict[str, Any]) -> None:
        self.messages.append(message)

    def recent(self) -> List[Dict[str, Any]]:
        return self.messages


class LongTermMemory:
    """Persistent key/fact store backed by SQLite."""

    def __init__(self, db_path: Optional[Any] = None) -> None:
        ensure_runtime_dirs()
        self.db_path = db_path or LONG_TERM_MEMORY_PATH
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                subject TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def store(self, category: str, subject: str, content: str) -> None:
        timestamp = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            "INSERT INTO facts (category, subject, content, created_at) VALUES (?, ?, ?, ?)",
            (category, subject, content, timestamp),
        )
        self.conn.commit()

    def recall(self, keyword: str, k: int = 5) -> List[Dict[str, Any]]:
        like = f"%{keyword}%"
        rows = self.conn.execute(
            """
            SELECT category, subject, content, created_at FROM facts
            WHERE subject LIKE ? OR content LIKE ?
            ORDER BY id DESC LIMIT ?
            """,
            (like, like, int(k)),
        ).fetchall()
        return [
            {"category": r[0], "subject": r[1], "content": r[2], "created_at": r[3]}
            for r in rows
        ]

    def count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM facts").fetchone()
        return int(row[0]) if row else 0

    def clear(self) -> None:
        self.conn.execute("DELETE FROM facts")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
