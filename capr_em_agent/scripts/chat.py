#!/usr/bin/env python3
"""Interactive multi-turn chat console for the autonomous agent.

Usage:
    python scripts/chat.py

Commands inside the console:
    /mode reactive     direct agent loop with retained context (default)
    /mode planning     plan-and-execute controller for the next question
    /reset             clear the conversation context
    /exit or /quit     leave the console
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from capr import (  # noqa: E402
    AutonomousAgent,
    ChatSession,
    LLMClient,
    LongTermMemory,
    PlanningAgent,
)

BANNER = (
    "CAPR interactive chat\n"
    "Type a question and press Enter. Commands: /mode reactive|planning, "
    "/reset, /exit"
)


def _print_result(result) -> None:
    print(f"\n{result.answer}")
    if result.sources:
        print("\nSources:")
        for source in result.sources:
            print(f"  - {source}")
    print()


def main() -> None:
    llm = LLMClient()
    if not llm.available:
        raise SystemExit(
            "Set the DEEPSEEK_API_KEY environment variable before starting the chat."
        )

    long_term = LongTermMemory()
    agent = AutonomousAgent(llm, long_term_memory=long_term)
    session = ChatSession(agent)
    planner = PlanningAgent(llm)
    mode = "reactive"

    print(BANNER)
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not question:
            continue
        if question in ("/exit", "/quit"):
            print("Bye.")
            break
        if question == "/reset":
            session.reset()
            print("[context cleared]\n")
            continue
        if question.startswith("/mode"):
            parts = question.split()
            if len(parts) == 2 and parts[1] in ("reactive", "planning"):
                mode = parts[1]
                print(f"[mode: {mode}]\n")
            else:
                print("[usage: /mode reactive|planning]\n")
            continue

        try:
            if mode == "planning":
                result = planner.run(question)
            else:
                result = session.send(question)
        except Exception as exc:  # keep the console alive on transient errors
            print(f"[error] {type(exc).__name__}: {exc}\n")
            continue

        _print_result(result)


if __name__ == "__main__":
    main()
