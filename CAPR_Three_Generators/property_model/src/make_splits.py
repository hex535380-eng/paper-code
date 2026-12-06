"""Freeze scaffold-grouped splits for both targets."""
import argparse
from features import load_target
from splits import build_splits
from config import N_REPEATS, N_OUTER_FOLDS, QUICK, QUICK_REPEATS, QUICK_FOLDS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["Td", "Dv"])
    a = ap.parse_args()
    reps = QUICK_REPEATS if QUICK else N_REPEATS
    folds = QUICK_FOLDS if QUICK else N_OUTER_FOLDS
    for t in a.targets:
        df = load_target(t)
        build_splits(df, t, n_repeats=reps, n_folds=folds)


if __name__ == "__main__":
    main()
