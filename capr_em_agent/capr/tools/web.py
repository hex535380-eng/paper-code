"""Web search tool for properties unavailable in local models."""
from __future__ import annotations

from typing import Any, Dict

from capr_core.web_search import search


def web_search(query: str, k: int = 5) -> Dict[str, Any]:
    """Search the web and return ranked results."""
    results = search(query, top=int(k))
    return {"query": query, "results": results}


WEB_PARAMETERS: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {"type": "string"},
        "k": {"type": "integer", "default": 5},
    },
    "required": ["query"],
}


def register(registry: Any) -> None:
    registry.register(
        name="web_search",
        description=(
            "Search the web for facts or properties not predicted locally, "
            "such as impact sensitivity, density, oxygen balance or enthalpy."
        ),
        parameters=WEB_PARAMETERS,
        function=web_search,
    )
