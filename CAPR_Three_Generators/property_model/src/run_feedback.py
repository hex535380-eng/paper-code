"""Run the active feedback loop for both targets and aggregate across seeds."""
import argparse
import numpy as np
import pandas as pd

from config import (SEEDS, TARGETS, FEEDBACK_STRATEGIES, FEEDBACK_BATCH,
                    FEEDBACK_ROUNDS, TABPFN_DEFAULT_N_EST, FB_DIR)
from features import load_target, get_feature_matrix
from splits import load_splits
from feedback import run_feedback_loop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["Td", "Dv"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds = SEEDS[:1] if a.quick else SEEDS
    rounds = 3 if a.quick else FEEDBACK_ROUNDS

    for t in a.targets:
        df = load_target(t)
        X, _ = get_feature_matrix(df, t)
        col = TARGETS[t]["col"]
        y = df[col].to_numpy(float)
        splits = load_splits(t)
        dev = np.array(splits["dev_idx"])
        groups = splits["groups"]
        # quality threshold = 75th percentile of the development target
        threshold = float(np.quantile(y[dev], 0.75))

        rows = []
        for sd in seeds:
            r = run_feedback_loop(
                X[dev], y[dev], [groups[i] for i in dev], t, threshold,
                strategies=FEEDBACK_STRATEGIES, n_init=40,
                batch=FEEDBACK_BATCH, n_rounds=rounds,
                n_estimators=TABPFN_DEFAULT_N_EST, seed=sd)
            for d in r:
                d["seed"] = sd
            rows.extend(r)
        out = pd.DataFrame(rows)
        out["threshold"] = threshold
        out.to_csv(FB_DIR / f"feedback_{t}.csv", index=False, encoding="utf-8-sig")
        print(f"[{t}] threshold={threshold:.1f}, rows={len(out)}")


if __name__ == "__main__":
    main()
