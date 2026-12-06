"""
Risk-aware molecular screening using the calibrated posterior.

Instead of ranking molecules by a single point estimate (which lets a poor
predictor's errors directly drive decisions), decisions are made from the
predictive distribution. We provide:
  * greedy point ranking (the conventional, uncertainty-blind baseline);
  * UCB  : optimistic quantile, point + beta * posterior std;
  * PI   : posterior probability of exceeding a quality threshold, P(y>t);
  * EI   : expected improvement over the threshold, E[(y-t)+].
PI/EI are integrated numerically from the posterior quantiles. High-uncertainty
molecules are handled explicitly rather than trusted at face value.
"""
from __future__ import annotations
import numpy as np


def _posterior_grid(quantiles, levels, n_dense=200):
    """Build a dense per-molecule value grid and CDF weights from quantiles."""
    n = quantiles.shape[0]
    grids = np.zeros((n, n_dense))
    weights = np.zeros((n, n_dense))
    for i in range(n):
        q = quantiles[i]
        lo, hi = q[0], q[-1]
        # pad slightly beyond the extreme quantiles for tail mass
        span = hi - lo
        g = np.linspace(lo - 0.05 * span, hi + 0.05 * span, n_dense)
        cdf = np.interp(g, q, levels, left=0.0, right=1.0)
        w = np.diff(np.r_[0, cdf])
        w = w / w.sum()
        grids[i] = g
        weights[i] = w
    return grids, weights


def acquisition_scores(post, threshold, beta=1.96):
    """Return acquisition score per molecule for each strategy (higher better)."""
    point = post.point
    std = post.native_std()
    grids, weights = _posterior_grid(post.quantiles, post.levels)

    pi = np.zeros(len(point))
    ei = np.zeros(len(point))
    for i in range(len(point)):
        g, w = grids[i], weights[i]
        above = g > threshold
        pi[i] = w[above].sum()
        ei[i] = (w * np.maximum(g - threshold, 0.0)).sum()

    return {
        "greedy_point": point,
        "UCB": point + beta * std,
        "PI": pi,
        "EI": ei,
    }


def rank_molecules(post, threshold, strategy="EI", beta=1.96):
    """Indices ordered from most to least preferred under a strategy."""
    scores = acquisition_scores(post, threshold, beta)[strategy]
    return np.argsort(-scores), scores


def screening_precision_at_k(y_true, ranked_idx, threshold, k=20):
    """Fraction of the top-k that truly exceed the quality threshold."""
    top = ranked_idx[:k]
    return float(np.mean(y_true[top] >= threshold))
