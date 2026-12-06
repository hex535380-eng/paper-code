"""Reflection and self-correction policies.

The reflection policy decides whether a failed or weak tool call should be
retried with adjusted arguments, and it can ask the language model to rewrite a
search query when the returned evidence is sparse or low scoring. Retries are
bounded to prevent loops.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

# Error types that indicate a transient condition worth one retry.
_RETRYABLE = {"timeout", "connection", "rate limit", "temporarily"}
_MAX_RETRIES = 2
_WEAK_SCORE = 0.15


class ReflectionPolicy:
    def __init__(self, max_retries: int = _MAX_RETRIES) -> None:
        self.max_retries = int(max_retries)

    def should_retry(
        self,
        tool: str,
        error: Optional[str],
        attempts: int,
    ) -> bool:
        if attempts >= self.max_retries:
            return False
        if not error:
            return False
        lowered = error.lower()
        return any(marker in lowered for marker in _RETRYABLE)

    def is_weak_evidence(self, observation: Dict[str, Any]) -> bool:
        """Detect empty or low-score retrieval results."""
        hits: List[Dict[str, Any]] = observation.get("hits", [])
        if not hits:
            return True
        top_score = max(float(h.get("score", 0.0)) for h in hits)
        return top_score < _WEAK_SCORE

    def rewrite_query(
        self,
        llm: Any,
        query: str,
        reason: str,
    ) -> Optional[str]:
        """Ask the model for a broader or alternative search query."""
        if not getattr(llm, "available", False):
            return None
        messages = [
            {
                "role": "system",
                "content": (
                    "Return one JSON object of the form "
                    '{"query": "rewritten search query"}. Broaden terminology, '
                    "add synonyms and keep the scientific intent."
                ),
            },
            {
                "role": "user",
                "content": f"Original query: {query}\nProblem: {reason}",
            },
        ]
        parsed = llm.complete_json(messages)
        rewritten = parsed.get("query")
        return rewritten if isinstance(rewritten, str) and rewritten.strip() else None
