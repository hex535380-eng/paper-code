# -*- coding: utf-8 -*-
"""Small sklearn-compatible wrappers for third-party regressors.

Some CatBoost versions do not expose the newest sklearn tag API used by recent
scikit-learn releases. This wrapper keeps CatBoost inside sklearn Pipelines and
RandomizedSearchCV while preserving standard get_params/set_params behavior.
"""

from __future__ import annotations

from sklearn.base import BaseEstimator, RegressorMixin


class SklearnCatBoostRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        iterations: int = 600,
        depth: int = 6,
        learning_rate: float = 0.05,
        l2_leaf_reg: float = 3.0,
        subsample: float = 0.8,
        random_strength: float = 1.0,
        loss_function: str = "RMSE",
        random_seed: int = 42,
        verbose: bool = False,
        allow_writing_files: bool = False,
        thread_count: int = -1,
    ):
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.subsample = subsample
        self.random_strength = random_strength
        self.loss_function = loss_function
        self.random_seed = random_seed
        self.verbose = verbose
        self.allow_writing_files = allow_writing_files
        self.thread_count = thread_count

    def fit(self, X, y):
        from catboost import CatBoostRegressor
        self.model_ = CatBoostRegressor(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            l2_leaf_reg=self.l2_leaf_reg,
            subsample=self.subsample,
            random_strength=self.random_strength,
            loss_function=self.loss_function,
            random_seed=self.random_seed,
            verbose=self.verbose,
            allow_writing_files=self.allow_writing_files,
            thread_count=self.thread_count,
        )
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)
