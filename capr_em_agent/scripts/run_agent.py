#!/usr/bin/env python3
"""Command-line entry point for the autonomous agent.

Modes:
    reactive  single agent loop with memory and reflection (default)
    planning  plan-and-execute controller for complex multi-step tasks

The question is passed with --question or as a positional argument.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from capr import (  # noqa: E402
    AutonomousAgent,
    LLMClient,
    LongTermMemory,
    PlanningAgent,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the autonomous agent")
    parser.add_argument("question", nargs="?", help="Question or design instruction")
    parser.add_argument("--question", dest="question_opt", help="Question text")
    parser.add_argument(
        "--mode",
        choices=["reactive", "planning"],
        default="reactive",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--no-long-term-memory", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    question = args.question_opt or args.question
    if not question:
        raise SystemExit("Provide a question, e.g. python scripts/run_agent.py \"Predict TNT\"")

    llm = LLMClient(model=args.model)
    if not llm.available:
        raise SystemExit(
            "Set the DEEPSEEK_API_KEY environment variable before running the agent."
        )

    long_term = None if args.no_long_term_memory else LongTermMemory()

    if args.mode == "planning":
        agent = PlanningAgent(llm)
        result = agent.run(question)
    else:
        agent = AutonomousAgent(
            llm,
            long_term_memory=long_term,
            max_steps=args.max_steps,
        )
        result = agent.run(question)

    print(result.answer)
    if result.sources:
        print("\nSources:")
        for source in result.sources:
            print(f"  - {source}")


if __name__ == "__main__":
    main()
