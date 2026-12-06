"""Persistent multi-conversation store.

Conversations, their display messages and the serialisable model wire messages
are kept in SQLite so the sidebar (recent and pinned chats) and full histories
survive a reload or server restart. Each conversation's ChatSession is rebuilt
on demand from the stored wire messages.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id() -> str:
    return uuid.uuid4().hex


def serialize_wire_message(message: Any) -> Dict[str, Any]:
    """Convert one working-memory message into a JSON-safe wire dict."""
    if isinstance(message, dict):
        return {k: v for k, v in message.items() if v is not None}
    # OpenAI pydantic assistant message object.
    if hasattr(message, "model_dump"):
        data = message.model_dump(exclude_none=True)
        out: Dict[str, Any] = {"role": data.get("role", "assistant")}
        if data.get("content") is not None:
            out["content"] = data["content"]
        if data.get("tool_calls"):
            out["tool_calls"] = [
                {
                    "id": call.get("id"),
                    "type": "function",
                    "function": {
                        "name": call["function"].get("name"),
                        "arguments": call["function"].get("arguments"),
                    },
                }
                for call in data["tool_calls"]
            ]
        return out
    return {"role": "assistant", "content": str(message)}


class ConversationStore:
    """SQLite-backed store holding every conversation and its history."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                pinned INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                messages_json TEXT NOT NULL,
                wire_json TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    # ------------------------------------------------------------ create / get
    def create(self, title: str = "New chat") -> Dict[str, Any]:
        cid = new_id()
        now = now_iso()
        with self._lock:
            self.conn.execute(
                "INSERT INTO conversations (id,title,pinned,created_at,updated_at,messages_json,wire_json) "
                "VALUES (?,?,?,?,?,?,?)",
                (cid, title, 0, now, now, "[]", "[]"),
            )
            self.conn.commit()
        return self.get(cid)

    @staticmethod
    def _row_to_dict(row) -> Dict[str, Any]:
        return {
            "id": row[0],
            "title": row[1],
            "pinned": bool(row[2]),
            "created_at": row[3],
            "updated_at": row[4],
            "messages": json.loads(row[5]),
            "wire": json.loads(row[6]),
        }

    def get(self, cid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self.conn.execute(
                "SELECT id,title,pinned,created_at,updated_at,messages_json,wire_json "
                "FROM conversations WHERE id=?",
                (cid,),
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def list_meta(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT id,title,pinned,created_at,updated_at FROM conversations"
            ).fetchall()
        metas = [
            {"id": r[0], "title": r[1], "pinned": bool(r[2]),
             "created_at": r[3], "updated_at": r[4]}
            for r in rows
        ]
        # Stable two-key sort: most recent first, pinned group floated to top.
        metas.sort(key=lambda m: m["updated_at"], reverse=True)
        metas.sort(key=lambda m: m["pinned"], reverse=True)
        return metas

    def delete(self, cid: str) -> bool:
        with self._lock:
            cursor = self.conn.execute("DELETE FROM conversations WHERE id=?", (cid,))
            self.conn.commit()
            return cursor.rowcount > 0

    def set_pinned(self, cid: str, pinned: bool) -> Optional[Dict[str, Any]]:
        with self._lock:
            self.conn.execute(
                "UPDATE conversations SET pinned=? WHERE id=?",
                (1 if pinned else 0, cid),
            )
            self.conn.commit()
        return self.get(cid)

    def rename(self, cid: str, title: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            self.conn.execute(
                "UPDATE conversations SET title=? WHERE id=?", (title, cid)
            )
            self.conn.commit()
        return self.get(cid)

    def save_state(
        self,
        cid: str,
        messages: List[Dict[str, Any]],
        wire: List[Dict[str, Any]],
        title: Optional[str] = None,
    ) -> None:
        messages_blob = json.dumps(messages, ensure_ascii=False)
        wire_blob = json.dumps(wire, ensure_ascii=False)
        with self._lock:
            if title:
                self.conn.execute(
                    "UPDATE conversations SET messages_json=?, wire_json=?, updated_at=?, title=? "
                    "WHERE id=?",
                    (messages_blob, wire_blob, now_iso(), title, cid),
                )
            else:
                self.conn.execute(
                    "UPDATE conversations SET messages_json=?, wire_json=?, updated_at=? WHERE id=?",
                    (messages_blob, wire_blob, now_iso(), cid),
                )
            self.conn.commit()

    def ensure_default(self) -> Dict[str, Any]:
        """Return the most relevant conversation, creating one if none exist."""
        metas = self.list_meta()
        if metas:
            return self.get(metas[0]["id"])
        return self.create()
