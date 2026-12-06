"""Combine summary.csv files from several run directories (e.g. ablations) into
one comparison table.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", default="run_comparison.csv")
    args = ap.parse_args()
    parts = []
    for d in args.dirs:
        p = Path(d) / "summary.csv"
        if not p.exists():
            print(f"skip {d}: no summary.csv")
            continue
        df = pd.read_csv(p)
        df.insert(0, "run", p.parent.name)
        parts.append(df)
    if not parts:
        raise SystemExit("No summary.csv files found.")
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
