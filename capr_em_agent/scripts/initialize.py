#!/usr/bin/env python3
"""One-time project initialization.

Components:
    ml          validate and export the TabPFN property models
    literature  build the local full-text retrieval index
    generators  train and persist the RNN/VAE/Transformer generators
    all         run every component in order

Each component is idempotent: rerunning it reuses existing artifacts unless
--force is supplied. No component is triggered automatically during inference.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from capr_core.paths import (  # noqa: E402
    PROPERTY_MODELS_DIR,
    PROPERTY_ENGINE,
    ensure_runtime_dirs,
)


def _run(command: list, cwd: Path) -> None:
    print(f"[run] {' '.join(command)} (cwd={cwd})")
    subprocess.run(command, cwd=str(cwd), check=True)


# Ordered validation steps, matching the property-engine pipeline. Each script
# is run with the current interpreter so that the active environment (including
# Windows conda) is used. This avoids relying on a POSIX shell or WSL.
_ML_VALIDATION_STEPS = [
    "make_splits.py",
    "run_validation.py",
    "run_feedback.py",
    "plotting.py",
    "plotting_advanced.py",
]


def prepare_ml(force: bool) -> None:
    ensure_runtime_dirs()
    src_dir = PROPERTY_ENGINE / "src"
    # Validation stage: scaffold splits, held-out evaluation and uncertainty.
    for script in _ML_VALIDATION_STEPS:
        _run([sys.executable, str(Path("src") / script)], cwd=PROPERTY_ENGINE)
    # Export deployment bundles into the project model directory.
    export = src_dir / "export_generator_models.py"
    _run(
        [
            sys.executable,
            str(export),
            "--output-dir",
            str(PROPERTY_MODELS_DIR),
        ],
        cwd=PROPERTY_ENGINE,
    )


def prepare_literature(force: bool, expected: int | None) -> None:
    from capr_core.literature_rag import LiteratureIndex

    index = LiteratureIndex(verbose=True)
    if index.is_loaded and not force:
        print("[reuse] literature index already built")
        return
    index.build()
    if expected is not None and index.n_files() != int(expected):
        raise RuntimeError(
            f"Expected {expected} indexed files, found {index.n_files()}"
        )


def prepare_generators(force: bool) -> None:
    from capr_core.finetuned_generators import KINDS, train_once

    for kind in KINDS:
        if force:
            train_once(kind, overwrite=True)
        else:
            try:
                train_once(kind)
            except FileNotFoundError:
                train_once(kind)


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize project artifacts")
    parser.add_argument(
        "--component",
        choices=["ml", "literature", "generators", "all"],
        default="all",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--expected-literature", type=int, default=None)
    args = parser.parse_args()

    ensure_runtime_dirs()
    if args.component in ("ml", "all"):
        prepare_ml(args.force)
    if args.component in ("literature", "all"):
        prepare_literature(args.force, args.expected_literature)
    if args.component in ("generators", "all"):
        prepare_generators(args.force)
    print("[complete] initialization finished")


if __name__ == "__main__":
    main()
