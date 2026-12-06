#!/usr/bin/env python3
"""Build GuacaMol pretraining caches for the VAE and Transformer.

The RNN generator reuses its own fixed-vocabulary checkpoint and does not need
this step. Run this once before 'initialize.py --component generators' when
the generation_suite/cache folder contains only the placeholder file.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from capr_core.paths import GENERATION_SUITE  # noqa: E402

if str(GENERATION_SUITE) not in sys.path:
    sys.path.insert(0, str(GENERATION_SUITE))

GUACAMOL_CSV = (
    GENERATION_SUITE / "external" / "RNN_generation" / "data" / "guacamol_train.csv"
)
DOMAIN_CSV = (
    GENERATION_SUITE / "data" / "finetune" /
    "emsmiles_canonical_nostereo_unique_1329.csv"
)
CACHE_DIR = GENERATION_SUITE / "cache"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build GuacaMol pretraining caches for VAE and Transformer"
    )
    parser.add_argument("--kind", choices=["vae", "transformer", "all"], default="all")
    parser.add_argument("--size", type=int, default=20000,
                        help="Number of GuacaMol SMILES sampled for pretraining")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--maxlen", type=int, default=120)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch

    from multigen.common import canonical_nostereo, load_smiles
    from multigen.neural import build_pretrain_cache, save_pretrain_cache

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    kinds = ["vae", "transformer"] if args.kind == "all" else [args.kind]

    domain = list(
        dict.fromkeys(
            canonical for s in load_smiles(DOMAIN_CSV)
            if (canonical := canonical_nostereo(s))
        )
    )
    raw = load_smiles(GUACAMOL_CSV)
    random.seed(args.seed)
    pretrain = random.sample(raw, min(args.size, len(raw)))

    for kind in kinds:
        target = CACHE_DIR / f"{kind}_n{len(pretrain)}_ep{args.epochs}.pt"
        if target.exists() and not args.force:
            print(f"[reuse] {target}")
            continue
        # Keep exactly one cache per kind so the generator loader is unambiguous.
        for old in CACHE_DIR.glob(f"{kind}_n*_ep*.pt"):
            old.unlink()
        print(
            f"[build] {kind}: {len(pretrain)} pretrain SMILES, "
            f"{args.epochs} epochs on {device}",
            flush=True,
        )
        cache = build_pretrain_cache(
            kind,
            pretrain,
            domain,
            args.maxlen,
            args.batch,
            device,
            args.seed,
            args.epochs,
        )
        save_pretrain_cache(cache, target)
        print(f"[saved] {target}", flush=True)


if __name__ == "__main__":
    main()
