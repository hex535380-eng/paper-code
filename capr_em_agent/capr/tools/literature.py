"""Local literature retrieval and reference lookup tools."""
from __future__ import annotations

from typing import Any, Dict

from capr_core.literature_rag import LiteratureIndex
from capr_core.refs import ReferenceLibrary


def search_literature(query: str, k: int = 5) -> Dict[str, Any]:
    """Search the local full-text literature index."""
    index = LiteratureIndex(verbose=False)
    if index.n_files() == 0:
        return {
            "query": query,
            "hits": [],
            "note": "Literature index is empty. Build it with the indexing command first.",
        }

    hits = index.search(query, k=int(k), threshold=0.12)
    return {
        "query": query,
        "hits": [
            {"text": h.text[:400], "source": h.source, "score": float(h.score)}
            for h in hits
        ],
        "sources": [h.source for h in hits],
    }


def find_references(query: str, k: int = 6) -> Dict[str, Any]:
    """Return formatted citations from the reference library."""
    library = ReferenceLibrary(verbose=False)
    refs = library.find(query, k=int(k))
    return {
        "query": query,
        "references": [r.cite_text() for r in refs],
    }


LITERATURE_PARAMETERS: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {"type": "string"},
        "k": {"type": "integer", "default": 5},
    },
    "required": ["query"],
}

REFERENCE_PARAMETERS: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {"type": "string"},
        "k": {"type": "integer", "default": 6},
    },
    "required": ["query"],
}


def register(registry: Any) -> None:
    registry.register(
        name="search_literature",
        description=(
            "Search the local full-text paper library and return evidence "
            "snippets with their source files."
        ),
        parameters=LITERATURE_PARAMETERS,
        function=search_literature,
    )
    registry.register(
        name="find_references",
        description=(
            "Return formatted citations with authors, year, journal and DOI "
            "for a topic."
        ),
        parameters=REFERENCE_PARAMETERS,
        function=find_references,
    )
