"""Tool registration entry point.

Importing this module builds the shared registry with every available tool.
"""
from __future__ import annotations

from capr.registry import ToolRegistry, registry as default_registry
from capr.tools import design, literature, predict, web


def build_registry() -> ToolRegistry:
    tool_registry = ToolRegistry()
    predict.register(tool_registry)
    literature.register(tool_registry)
    web.register(tool_registry)
    design.register(tool_registry)
    return tool_registry


def register_default() -> None:
    predict.register(default_registry)
    literature.register(default_registry)
    web.register(default_registry)
    design.register(default_registry)


register_default()

__all__ = ["build_registry", "default_registry"]
