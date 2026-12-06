# -*- coding: utf-8 -*-
"""memory.py - lightweight session memory for the chat agent.

Keeps the recent dialogue, remembers the last predicted SMILES and the last
search config, and resolves simple anaphora ("again / that molecule / rerun").
"""

from __future__ import annotations

import re
from collections import deque
from typing import Any, Dict, Optional

_ANAPHORA_RE = re.compile(
    r"again|same|that molecule|that one|it again|rerun|re-run",
    flags=re.IGNORECASE,
)


class SessionMemory:
    def __init__(self, maxlen: int = 30) -> None:
        self.history: deque = deque(maxlen=maxlen)
        self.last_predict_smiles: Optional[str] = None
        self.last_predict_name: Optional[str] = None
        self.last_task_cfg: Optional[Dict[str, Any]] = None
        self.last_task_summary: str = ""

    # ------------------------------------------------------------------ #
    def record_user(self, question: str) -> None:
        self.history.append({"role": "user", "text": question})

    def record_assistant(self, kind: str, text: str) -> None:
        self.history.append({"role": "assistant", "kind": kind, "text": text[:500]})

    # ------------------------------------------------------------------ #
    def remember_predict(self, smiles: str, name: Optional[str] = None) -> None:
        self.last_predict_smiles = smiles
        self.last_predict_name = name

    def remember_task(self, cfg: Dict[str, Any], summary: str) -> None:
        self.last_task_cfg = cfg
        self.last_task_summary = summary

    # ------------------------------------------------------------------ #
    def wants_anaphora(self, question: str) -> bool:
        """Does this question refer back to a previous molecule/search?"""
        if not _ANAPHORA_RE.search(question):
            return False
        return True

    def resolve_predict_anaphora(self, question: str) -> Optional[str]:
        """Return the remembered SMILES if the question refers to it."""
        if not self.last_predict_smiles:
            return None
        # Require both an anaphoric cue and a predict-ish intent.
        if _ANAPHORA_RE.search(question) and re.search(
            r"predict|properties|detonation|decomposition|Dv|Tdec|SAScore",
            question,
            flags=re.IGNORECASE,
        ):
            return self.last_predict_smiles
        return None

    def context_text(self, n: int = 8, max_chars: int = 1400) -> str:
        """Recent dialogue as a compact string for LLM grounding."""
        items = list(self.history)[-n:]
        lines = []
        for it in items:
            role = "User" if it["role"] == "user" else "Assistant"
            t = it["text"].replace("\n", " ")[:200]
            lines.append(f"{role}: {t}")
        text = "\n".join(lines)
        return text[:max_chars]
