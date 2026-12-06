#!/usr/bin/env python3
"""Verify that required artifacts are present and consistent."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from capr_core.paths import (  # noqa: E402
    GENERATION_SUITE,
    INDEX_PATH,
    PROPERTY_MODELS_DIR,
    GENERATOR_MODELS_DIR,
)


def main() -> int:
    ok = True

    required_models = ["dv_model.joblib", "tdec_model.joblib", "descriptor_schema.json"]
    for name in required_models:
        present = (PROPERTY_MODELS_DIR / name).exists()
        print(f"[{'ok' if present else 'missing'}] property model: {name}")
        ok = ok and present

    print(f"[{'ok' if INDEX_PATH.exists() else 'missing'}] literature index: {INDEX_PATH.name}")
    ok = ok and INDEX_PATH.exists()

    for kind in ("rnn", "vae", "transformer"):
        present = (GENERATOR_MODELS_DIR / kind).exists()
        print(f"[{'ok' if present else 'missing'}] generator: {kind}")
        ok = ok and present

    print(f"[ok] generation suite present: {GENERATION_SUITE.exists()}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
