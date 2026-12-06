"""
Out-of-distribution / applicability-domain analysis.

Two complementary novelty views are computed on the fold-local preprocessed
RDKit2D features:
  * Williams leverage h_i = x_i^T (X^T X)^-1 x_i, with warning threshold 3p/n;
  * nearest-neighbour distance and Mahalanobis distance to the training cloud.
These feature-space novelty signals are then coupled to the model-side
uncertainty (posterior width) and to the realised error. A well-behaved
probabilistic predictor should show wider intervals and larger errors for more
novel molecules, so uncertainty itself acts as an OOD indicator.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import stats


@dataclass
class ApplicabilityDomain:
    XtX_inv: np.ndarray
    mean: np.ndarray
    cov_inv: np.ndarray
    X_train: np.ndarray
    n: int
    p: int

    @property
    def hat_threshold(self) -> float:
        return 3.0 * (self.p + 1) / self.n

    @classmethod
    def fit(cls, X_train_proc: np.ndarray) -> "ApplicabilityDomain":
        X = np.asarray(X_train_proc, float)
        n, p = X.shape
        XtX_inv = np.linalg.pinv(X.T @ X)
        mean = X.mean(axis=0)
        cov = np.cov(X, rowvar=False)
        cov = cov + np.eye(p) * 1e-6 * np.trace(cov) / p
        return cls(XtX_inv, mean, np.linalg.pinv(cov), X, n, p)

    def leverage(self, X_proc) -> np.ndarray:
        X = np.asarray(X_proc, float)
        return np.einsum("ij,jk,ik->i", X, self.XtX_inv, X)

    def mahalanobis(self, X_proc) -> np.ndarray:
        X = np.asarray(X_proc, float)
        d = X - self.mean
        return np.sqrt(np.einsum("ij,jk,ik->i", d, self.cov_inv, d))

    def nn_distance(self, X_proc) -> np.ndarray:
        X = np.asarray(X_proc, float)
        # chunked Euclidean nearest-neighbour to bound memory
        out = np.zeros(len(X))
        for i in range(len(X)):
            d = np.linalg.norm(self.X_train - X[i], axis=1)
            out[i] = d.min()
        return out

    def score(self, X_proc) -> dict:
        lev = self.leverage(X_proc)
        return {
            "leverage": lev,
            "mahalanobis": self.mahalanobis(X_proc),
            "nn_distance": self.nn_distance(X_proc),
            "outside_hat": lev > self.hat_threshold,
        }


def novelty_uncertainty_coupling(novelty, posterior_width, abs_error):
    """Spearman coupling among novelty, model uncertainty and realised error."""
    def rho(a, b):
        return float(stats.spearmanr(a, b).statistic)
    return {
        "rho_novelty_width": rho(novelty, posterior_width),
        "rho_novelty_error": rho(novelty, abs_error),
        "rho_width_error": rho(posterior_width, abs_error),
    }


def stratified_by_novelty(novelty, posterior_width, abs_error, lo, hi, y, n_bins=5):
    """Mean novelty/width/error/coverage within increasing novelty bins."""
    order = np.argsort(novelty)
    rows = []
    for b in np.array_split(order, n_bins):
        rows.append({
            "novelty_mean": float(np.mean(novelty[b])),
            "width_mean": float(np.mean(posterior_width[b])),
            "abs_error_mean": float(np.mean(abs_error[b])),
            "coverage": float(np.mean((y[b] >= lo[b]) & (y[b] <= hi[b]))),
            "n": int(len(b)),
        })
    return rows
