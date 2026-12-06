"""Sensitivity analysis for the feasibility thresholds and CAPR preference weights.

Operates on the per-round prediction table saved by the active-learning run
(<output>/<gen>/<pref>/all_rounds_predictions.csv) so it needs no re-generation.
Reports, for a grid of Dv/Tdec thresholds and CAPR weight pairs, the feasible
counts and top-10 means, exposing whether conclusions are robust to the chosen
cutoffs (7500 / 212) and weights.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.capr.capr_engine import capr_rank

DV_GRID = [7300, 7400, 7500, 7600, 7700]
TDEC_GRID = [200, 206, 212, 218, 224]
WEIGHT_GRID = [(0.33, 0.67), (0.50, 0.50), (0.67, 0.33)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-csv", required=True, help="all_rounds_predictions.csv (may contain multiple rounds/prefs)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.pred_csv)
    rows = []
    for (pref, r), g in df.groupby(["preference", "round"]):
        for dv_min in DV_GRID:
            for tdec_min in TDEC_GRID:
                mean_ok = (g["Dv_pred"] > dv_min) & (g["Tdec_pred"] > tdec_min)
                lcb_ok = (g["Dv_lcb"] > dv_min) & (g["Tdec_lcb"] > tdec_min)
                feas = g[mean_ok]
                for w_low, w_high in WEIGHT_GRID:
                    top_dv = top_td = None
                    if len(feas):
                        ranked = capr_rank(
                            feas, main="Dv_lcb", aux="Tdec_lcb", main_dir="max", aux_dir="max",
                            preference=str(pref), n_scan=501, w_low=w_low, w_high=w_high,
                            feedback_fraction=0.5,
                        )
                        top_dv = float(ranked.head(10)["Dv_pred"].mean())
                        top_td = float(ranked.head(10)["Tdec_pred"].mean())
                    rows.append({
                        "preference": pref, "round": int(r),
                        "dv_min": dv_min, "tdec_min": tdec_min,
                        "w_low": w_low, "w_high": w_high,
                        "n_feasible_mean": int(mean_ok.sum()),
                        "n_feasible_lcb": int(lcb_ok.sum()),
                        "top10_mean_Dv": top_dv, "top10_mean_Tdec": top_td,
                    })
    out_df = pd.DataFrame(rows)
    out_path = Path(args.out or Path(args.pred_csv).with_name("sensitivity_grid.csv"))
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    # Compact console summary: how much do feasible counts vary at the default round.
    print(f"wrote {out_path} ({len(out_df)} rows)")
    piv = out_df.pivot_table(index=["dv_min", "tdec_min"], values="n_feasible_mean",
                             aggfunc="mean")
    print(piv.to_string())


if __name__ == "__main__":
    main()
