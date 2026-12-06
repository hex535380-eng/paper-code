"""Autonomous agent framework for energetic-material design.

Public entry points:
    LLMClient: OpenAI-compatible language model client with tool calling
    AutonomousAgent: reactive agent loop with memory and reflection
    PlanningAgent: plan-and-execute controller for complex tasks
    LongTermMemory: persistent cross-session fact store
"""
from __future__ import annotations

from capr.agent import AutonomousAgent, ChatSession
from capr.llm_client import LLMClient
from capr.memory import LongTermMemory, WorkingMemory
from capr.planner import PlanningAgent
from capr.reflection import ReflectionPolicy

__all__ = [
    "LLMClient",
    "AutonomousAgent",
    "ChatSession",
    "PlanningAgent",
    "LongTermMemory",
    "WorkingMemory",
    "ReflectionPolicy",
]
