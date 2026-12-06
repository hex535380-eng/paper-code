"""
TabPFN model wrapper (the only learner in this study).

A dedicated fold object couples the fold-local preprocessing to the
TabPFNRegressor explicitly (rather than relying on an sklearn Pipeline whose
last step is called directly). It always transforms inputs through the fitted
preprocessor before TabPFN inference, while transparently forwarding
output_type / quantiles so the native posterior remains available.
"""
from __future__ import annotations
import numpy as np
from sklearn.pipeline import Pipeline

from config import TABPFN_DEVICE, TABPFN_DEFAULT_N_EST, QUANTILE_GRID
from features import preprocessing_steps


class TabPFNFold:
    """Preprocessing + TabPFN bound together for one fold."""

    def __init__(self, n_estimators=TABPFN_DEFAULT_N_EST, random_state=0):
        self.preprocessor = Pipeline(preprocessing_steps())
        from tabpfn import TabPFNRegressor
        self.regressor = TabPFNRegressor(
            n_estimators=n_estimators,
            device=TABPFN_DEVICE,
            ignore_pretraining_limits=True,
            random_state=random_state,
        )

    def fit(self, X, y):
        Xp = self.preprocessor.fit_transform(X)
        self.regressor.fit(Xp, y)
        return self

    def predict(self, X, output_type="mean", quantiles=None):
        Xp = self.preprocessor.transform(X)
        return self.regressor.predict(Xp, output_type=output_type,
                                      quantiles=quantiles)


def build_tabpfn(n_estimators: int = TABPFN_DEFAULT_N_EST,
                 random_state: int = 0) -> TabPFNFold:
    return TabPFNFold(n_estimators=n_estimators, random_state=random_state)


def posterior_outputs(fold: TabPFNFold, X, quantiles=None):
    """Native posterior summary dict from a fitted fold object."""
    quantiles = quantiles or QUANTILE_GRID
    out = fold.predict(X, output_type="main", quantiles=quantiles)
    q = np.asarray(out["quantiles"])
    if q.ndim == 2 and q.shape[0] == len(quantiles):
        q = q.T
    return {
        "mean": np.asarray(out["mean"]).ravel(),
        "median": np.asarray(out["median"]).ravel(),
        "mode": np.asarray(out["mode"]).ravel(),
        "quantiles": q,
        "quantile_levels": list(quantiles),
    }


def point_predict(fold: TabPFNFold, X, use: str = "median") -> np.ndarray:
    return np.asarray(fold.predict(X, output_type=use)).ravel()
