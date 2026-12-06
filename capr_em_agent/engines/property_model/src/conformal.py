"""
Grouped cross-conformal interval construction for TabPFN posterior predictions.

The module implements CQR-style and symmetric-score calibration using
scaffold-grouped folds. The resulting test-set coverage is evaluated
empirically. Cross-conformal procedures should not be described as providing
an exact finite-sample marginal-coverage guarantee unless the relevant
exchangeability assumptions and theoretical result are established for the
specific construction.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from model import build_tabpfn
from splits import _greedy_assign, target_bins


def _group_fold_indices(groups, y, target, k, seed):
    rng = np.random.default_rng(seed)
    bins = target_bins(y, target)
    labels = _greedy_assign(groups, bins, rng, k)
    out = []
    for f in range(k):
        cal = np.where(labels == f)[0]
        rest = np.where(labels != f)[0]
        out.append((np.sort(rest), np.sort(cal)))
    return out


def _band(pipe, X, qlo=0.05, qhi=0.95):
    q = np.asarray(pipe.predict(X, output_type="quantiles",
                                quantiles=[qlo, qhi]))
    if q.shape[0] == 2:
        q = q.T
    return q[:, 0], q[:, 1]


def _point_std(pipe, X):
    return np.asarray(pipe.predict(X, output_type="median")).ravel()


def cross_conformal_cqr(X, y, groups, X_new, target, alpha,
                        n_estimators, k=5, seed=0):
    folds = _group_fold_indices(groups, y, target, k, seed)
    E = []
    for rest, cal in folds:
        pipe = build_tabpfn(n_estimators=n_estimators, random_state=seed)
        pipe.fit(X[rest], y[rest])
        lo, hi = _band(pipe, X[cal])
        E.append(np.maximum(lo - y[cal], y[cal] - hi))
    E = np.concatenate(E)
    n = len(E)
    q_hat = float(np.quantile(E, np.ceil((n + 1) * (1 - alpha)) / n,
                              method="higher"))

    full = build_tabpfn(n_estimators=n_estimators, random_state=seed)
    full.fit(X, y)
    lo_new, hi_new = _band(full, X_new)
    return {
        "lo": lo_new - q_hat, "hi": hi_new + q_hat,
        "native_lo": lo_new, "native_hi": hi_new,
        "q_hat": q_hat, "method": "cross_cqr",
    }


def symmetric_conformal(X, y, groups, X_new, target, alpha,
                        n_estimators, k=5, seed=0):
    """Symmetric-score cross-conformal interval around the posterior median."""
    folds = _group_fold_indices(groups, y, target, k, seed)
    E = []
    for rest, cal in folds:
        pipe = build_tabpfn(n_estimators=n_estimators, random_state=seed)
        pipe.fit(X[rest], y[rest])
        p = _point_std(pipe, X[cal])
        E.append(np.abs(y[cal] - p))
    E = np.concatenate(E)
    n = len(E)
    q_hat = float(np.quantile(E, np.ceil((n + 1) * (1 - alpha)) / n,
                              method="higher"))
    full = build_tabpfn(n_estimators=n_estimators, random_state=seed)
    full.fit(X, y)
    point = _point_std(full, X_new)
    return {
        "lo": point - q_hat, "hi": point + q_hat,
        "native_lo": point - q_hat, "native_hi": point + q_hat,
        "q_hat": q_hat, "method": "symmetric",
    }


def _finite_sample_quantile(scores, alpha):
    """Conservative split/conformal-style order statistic; returns +inf if k=n+1."""
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    n = len(scores)
    if n == 0:
        raise ValueError("No finite calibration scores.")
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return float("inf")
    return float(np.sort(scores)[k - 1])


def cross_conformal_multi_levels(X, y, groups, X_new, target, levels,
                                 n_estimators, k=5, seed=0):
    """
    Fit fold models once and construct per-molecule intervals for multiple
    central nominal coverage levels. Returns long-format rows for native,
    cross-CQR-style and symmetric-score intervals.

    Coverage is evaluated empirically on the held-out test set. This
    cross-conformal construction should not be described as an exact
    finite-sample marginal-coverage guarantee without additional assumptions.
    """
    levels = sorted(set(float(v) for v in levels))
    if any(v <= 0 or v >= 1 for v in levels):
        raise ValueError("Coverage levels must lie strictly between 0 and 1.")
    qgrid = sorted(set([0.5] + [(1-v)/2 for v in levels] +
                       [1-(1-v)/2 for v in levels]))
    folds = _group_fold_indices(groups, y, target, k, seed)
    cqr_scores = {v: [] for v in levels}
    sym_scores = []
    for rest, cal in folds:
        model = build_tabpfn(n_estimators=n_estimators, random_state=seed)
        model.fit(X[rest], y[rest])
        q = np.asarray(model.predict(X[cal], output_type="quantiles", quantiles=qgrid))
        if q.shape == (len(qgrid), len(cal)):
            q = q.T
        if q.shape != (len(cal), len(qgrid)):
            raise ValueError(f"Unexpected quantile output shape: {q.shape}")
        qmap = {v:q[:,j] for j,v in enumerate(qgrid)}
        med = qmap[0.5]
        sym_scores.extend(np.abs(y[cal]-med).tolist())
        for level in levels:
            qlo=(1-level)/2; qhi=1-qlo
            lo=qmap[qlo]; hi=qmap[qhi]
            cqr_scores[level].extend(np.maximum(lo-y[cal], y[cal]-hi).tolist())

    full=build_tabpfn(n_estimators=n_estimators, random_state=seed)
    full.fit(X,y)
    qnew=np.asarray(full.predict(X_new,output_type="quantiles",quantiles=qgrid))
    if qnew.shape == (len(qgrid),len(X_new)): qnew=qnew.T
    if qnew.shape != (len(X_new),len(qgrid)):
        raise ValueError(f"Unexpected test quantile output shape: {qnew.shape}")
    qmap={v:qnew[:,j] for j,v in enumerate(qgrid)}
    med=qmap[0.5]
    rows=[]
    for level in levels:
        qlo=(1-level)/2; qhi=1-qlo
        native_lo=qmap[qlo]; native_hi=qmap[qhi]
        qc=_finite_sample_quantile(cqr_scores[level],1-level)
        qs=_finite_sample_quantile(sym_scores,1-level)
        bands={
            "native":(native_lo,native_hi),
            "cross_cqr":(native_lo-qc,native_hi+qc),
            "symmetric":(med-qs,med+qs),
        }
        for method,(lo,hi) in bands.items():
            for j in range(len(X_new)):
                rows.append({"test_row":j,"method":method,"level":level,
                             "lower":float(lo[j]),"upper":float(hi[j]),
                             "q_hat":0.0 if method=="native" else (qc if method=="cross_cqr" else qs)})
    return pd.DataFrame(rows)
