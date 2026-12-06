"""Tool registry for the autonomous agent.

Tools register themselves here with a JSON schema describing their arguments.
The agent sends these schemas to the language model and dispatches the returned
tool calls to the registered functions.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List

from capr.schemas import ToolSpec


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        function: Callable[..., Dict[str, Any]],
    ) -> None:
        if name in self._tools:
            raise ValueError(f"Tool already registered: {name}")
        self._tools[name] = ToolSpec(
            name=name,
            description=description,
            parameters=parameters,
            function=function,
        )

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        return self._tools[name]

    def names(self) -> List[str]:
        return list(self._tools)

    def schemas(self) -> List[Dict[str, Any]]:
        return [spec.schema() for spec in self._tools.values()]

    def dispatch(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        spec = self.get(name)
        return spec.function(**arguments)


# Shared registry instance populated by capr.tools on import.
registry = ToolRegistry()
