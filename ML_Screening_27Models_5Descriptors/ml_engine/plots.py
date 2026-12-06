from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


def _style():
    plt.rcParams.update({
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "axes.linewidth": 1.0,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": True,
        "axes.spines.right": True,
    })


def _rmse_value(y_true, y_pred):
    # Compatible with both old and new scikit-learn versions.
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def regression_metrics(y_true, y_pred):
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": _rmse_value(y_true, y_pred),
        "R": float(np.corrcoef(y_true, y_pred)[0, 1]) if len(y_true) > 1 else np.nan,
    }


def plot_pred_vs_exp(y_train, pred_train, y_test, pred_test, target_label: str, out_path: Path):
    _style()
    y_all = np.concatenate([np.asarray(y_train), np.asarray(y_test), np.asarray(pred_train), np.asarray(pred_test)])
    lo, hi = float(np.nanmin(y_all)), float(np.nanmax(y_all))
    pad = (hi - lo) * 0.08 if hi > lo else 1.0
    lo -= pad
    hi += pad
    test_m = regression_metrics(y_test, pred_test)
    train_m = regression_metrics(y_train, pred_train)

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.scatter(y_train, pred_train, s=28, alpha=0.70, edgecolor="white", linewidth=0.35, label=f"Train (R²={train_m['R2']:.3f})")
    ax.scatter(y_test, pred_test, s=34, alpha=0.88, edgecolor="white", linewidth=0.45, marker="s", label=f"Test (R²={test_m['R2']:.3f})")
    ax.plot([lo, hi], [lo, hi], color="black", lw=1.0, ls="--", alpha=0.75)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"Experimental {target_label}")
    ax.set_ylabel(f"Predicted {target_label}")
    ax.legend(frameon=False, loc="upper left")
    text = f"Test MAE = {test_m['MAE']:.2f}\nTest RMSE = {test_m['RMSE']:.2f}\nTest R = {test_m['R']:.3f}"
    ax.text(0.97, 0.05, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=8.6,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#d6dbe6", alpha=0.95))
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_top_models(df: pd.DataFrame, metric: str, out_path: Path, top_n: int = 20):
    _style()
    if metric not in df.columns or df.empty:
        return
    asc = metric.lower().endswith("mae") or metric.lower().endswith("rmse")
    d = df.sort_values(metric, ascending=asc).head(top_n).copy()
    labels = d["descriptor"].astype(str) + " | " + d["model"].astype(str)
    fig_h = max(3.2, 0.26 * len(d) + 1.2)
    fig, ax = plt.subplots(figsize=(7.0, fig_h))
    y = np.arange(len(d))[::-1]
    ax.barh(y, d[metric].values[::-1], height=0.72)
    ax.set_yticks(y)
    ax.set_yticklabels(labels.values[::-1])
    ax.set_xlabel(metric.replace("_", " "))
    ax.grid(axis="x", alpha=0.18)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(names: Sequence[str], values: Sequence[float], out_path: Path, top_n: int = 20):
    _style()
    vals = np.asarray(values, dtype=float)
    names = np.asarray(list(names))
    order = np.argsort(np.abs(vals))[-top_n:]
    fig, ax = plt.subplots(figsize=(5.4, max(3.2, 0.24 * len(order) + 1.0)))
    ax.barh(np.arange(len(order)), vals[order])
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(names[order])
    ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.18)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_y_randomization(real_score: float, random_scores: Sequence[float], out_path: Path):
    _style()
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.hist(random_scores, bins=14, alpha=0.80, edgecolor="white")
    ax.axvline(real_score, color="black", ls="--", lw=1.5, label=f"Real CV R² = {real_score:.3f}")
    ax.set_xlabel("Cross-validated R²")
    ax.set_ylabel("Frequency")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ad(distance, abs_error, threshold: Optional[float], out_path: Path):
    _style()
    fig, ax = plt.subplots(figsize=(4.8, 3.5))
    ax.scatter(distance, abs_error, s=28, alpha=0.78, edgecolor="white", linewidth=0.35)
    if threshold is not None:
        ax.axvline(threshold, color="black", lw=1.2, ls="--", label="AD threshold")
        ax.legend(frameon=False)
    ax.set_xlabel("Mean kNN distance to training set")
    ax.set_ylabel("Absolute prediction error")
    ax.grid(alpha=0.16)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
