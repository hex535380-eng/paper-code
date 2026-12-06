"""Regression metrics and confidence intervals (sklearn 1.9 compatible)."""
from __future__ import annotations
import numpy as np
from scipy import stats
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / np.where(np.abs(y_true) < 1e-9, np.nan, y_true)))
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(rmse),
        "MAPE": float(mape),
        "Pearson": float(stats.pearsonr(y_true, y_pred)[0]),
        "Spearman": float(stats.spearmanr(y_true, y_pred)[0]),
    }


def bootstrap_metric_ci(y_true, y_pred, metric_fn, n_boot=2000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(metric_fn(y_true[idx], y_pred[idx]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def calibration_curve_points(y_true, lo, hi, n_bins=10):
    """Per-bin empirical coverage against nominal 90/95% bands."""
    width = hi - lo
    order = np.argsort(width)
    bins = np.array_split(order, n_bins)
    rows = []
    for b in bins:
        rows.append({
            "width_mean": float(np.mean(width[b])),
            "coverage": float(np.mean((y_true[b] >= lo[b]) & (y_true[b] <= hi[b]))),
            "abs_error_mean": float(np.mean(np.abs(y_true[b] - (lo[b] + hi[b]) / 2))),
        })
    return rows
