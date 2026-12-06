"""Evaluate SMILES exported by an external generator (REINVENT4/MOSES) with the
same benchmark metrics used for the in-repo generators.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from multigen.benchmark import evaluate_generated
from multigen.common import load_smiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--external-csv", required=True)
    ap.add_argument("--train-csv", default=str(ROOT / "external/RNN_generation/data/emsmiles.csv"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    gen = load_smiles(args.external_csv)
    train = load_smiles(args.train_csv)
    metrics = evaluate_generated(gen, train)
    print(json.dumps(metrics, indent=2))
    if args.out:
        pd.DataFrame([metrics]).to_csv(args.out, index=False, encoding="utf-8-sig")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
