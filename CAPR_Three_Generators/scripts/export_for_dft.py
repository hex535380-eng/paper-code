"""Export top candidate molecules for downstream DFT/MD or experimental work.

Reads a CAPR results table (all_rounds_capr_ranked.csv or
all_rounds_feedback_selected.csv), keeps the top N unique molecules by their CAPR
rank, and writes:
  * an .sdf with predicted Dv/Tdec (and uncertainty) as SD tags,
  * a flat .csv with the same fields.

This closes the hand-off from computational screening to first-principles
validation; predicted values are clearly labeled as surrogate estimates.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-csv", required=True)
    ap.add_argument("--top-n", type=int, default=30)
    ap.add_argument("--out-stem", default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.input_csv)
    if "canonical_smiles" not in df.columns:
        raise ValueError("input must contain canonical_smiles")
    # Prefer an explicit CAPR rank/score column; else keep file order.
    for c in ("capr_rank", "rank", "capr_score"):
        if c in df.columns:
            df = df.sort_values(c, ascending=(c != "capr_score"))
            break
    df = df.drop_duplicates("canonical_smiles").head(args.top_n)

    stem = args.out_stem or str(Path(args.input_csv).with_name("candidates_for_dft"))
    writer = Chem.SDWriter(stem + ".sdf")
    keep_cols = [c for c in
                 ["canonical_smiles", "Dv_pred", "Tdec_pred", "Dv_std", "Tdec_std",
                  "Dv_lcb", "Tdec_lcb", "round", "preference"] if c in df.columns]
    for _, row in df.iterrows():
        mol = Chem.MolFromSmiles(str(row["canonical_smiles"]))
        if mol is None:
            continue
        mol = Chem.AddHs(mol)
        mol.SetProp("SMILES", str(row["canonical_smiles"]))
        for c in keep_cols[1:]:
            v = row[c]
            if pd.notna(v):
                mol.SetProp(c, str(v))
        mol.SetProp("NOTE", "Properties are surrogate ML predictions; verify by DFT/experiment.")
        writer.write(mol)
    writer.close()
    df[keep_cols].to_csv(stem + ".csv", index=False, encoding="utf-8-sig")
    print(f"wrote {stem}.sdf and {stem}.csv ({len(df)} candidates)")


if __name__ == "__main__":
    main()
