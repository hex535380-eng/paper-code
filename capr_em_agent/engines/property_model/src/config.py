"""
Global configuration for the single-combination study:
    TabPFN (tabular foundation model) + RDKit 2D descriptors.

Two regression targets share the same rigorous pipeline:
    Td : thermal decomposition temperature (onset-5), n=1028
    Dv : detonation velocity, n=903

All experiment-wide constants live here so results are reproducible.
"""
from __future__ import annotations
import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
SPLIT_DIR = ROOT / "data" / "splits"
RESULTS = ROOT / "results"
OOF_DIR = RESULTS / "oof"
TEST_DIR = RESULTS / "test"
UQ_DIR = RESULTS / "uq"
OOD_DIR = RESULTS / "ood"
FB_DIR = RESULTS / "feedback"
FIG_DIR = ROOT / "figures"
TAB_DIR = ROOT / "tables"
for _d in (SPLIT_DIR, OOF_DIR, TEST_DIR, UQ_DIR, OOD_DIR, FB_DIR, FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEEDS = [0, 1, 2, 3, 4]
SPLIT_SEED = 20261108
TEST_SIZE = 0.20
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3
N_REPEATS = 3
QUICK = False
QUICK_REPEATS = 1
QUICK_FOLDS = 2

# --------------------------------------------------------------------------- #
# Target registry (higher value is "better" for both Td and Dv screening)
# --------------------------------------------------------------------------- #
TARGETS = {
    "Td": {"file": "td_1028.csv", "col": "Td", "unit": "deg C",
           "higher_is_better": True},
    "Dv": {"file": "dv_903.csv", "col": "Dv", "unit": "m/s",
           "higher_is_better": True},
}

# --------------------------------------------------------------------------- #
# TabPFN settings (the ONLY model in this study)
# --------------------------------------------------------------------------- #
# Uses CUDA when available (e.g. RTX A6000); override with TABPFN_DEVICE=cpu/cuda.
TABPFN_DEVICE = os.environ.get("TABPFN_DEVICE", "cuda" if __import__("torch").cuda.is_available() else "cpu")
TABPFN_N_ESTIMATORS = [4, 8, 16, 32, 64]   # ensemble size; tuned in validation
TABPFN_DEFAULT_N_EST = 16
# RDKit2D has 217 descriptors, well below TabPFN's column limit, so no
# fold-internal column truncation is needed (unlike high-dimensional fingerprints).

# --------------------------------------------------------------------------- #
# Conformal / screening / active-feedback parameters
# --------------------------------------------------------------------------- #
CONFORMAL_LEVELS = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
QUANTILE_GRID = [0.01, 0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99]
N_CALIB_FOLDS = 5            # cross-conformal folds (2 in quick mode)
BOOTSTRAP_N = 2000
Y_SCRAMBLE_N = 100

# Active feedback loop simulation
FEEDBACK_BATCH = 10          # molecules "experimentally labelled" per round
FEEDBACK_ROUNDS = 15         # quick mode uses fewer
FEEDBACK_STRATEGIES = ["random", "greedy_point", "UCB", "EI", "PI"]
UCB_BETA = 1.96              # quantile multiplier for the UCB acquisition

# Plot style: minimal, white background, publication-quality
PLOT_RC = {
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.edgecolor": "#333333", "axes.linewidth": 0.8,
    "axes.grid": False, "figure.dpi": 150, "savefig.dpi": 300,
    "axes.spines.top": True, "axes.spines.right": True,
    "xtick.top": False, "ytick.right": False,
}
COLOR_MAIN = "#1a4f8b"
COLOR_WARN = "#b45309"
COLOR_BAD = "#b42318"
COLOR_GREY = "#9db3c8"


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
