from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Optional
import numpy as np

from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge, HuberRegressor,
    SGDRegressor, PassiveAggressiveRegressor, Lars, LassoLars, OrthogonalMatchingPursuit,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import LinearSVR, SVR, NuSVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
    AdaBoostRegressor, BaggingRegressor, HistGradientBoostingRegressor,
)
from sklearn.neural_network import MLPRegressor

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover
    XGBRegressor = None
try:
    from lightgbm import LGBMRegressor
except Exception:  # pragma: no cover
    LGBMRegressor = None
try:
    from catboost import CatBoostRegressor
except Exception:  # pragma: no cover
    CatBoostRegressor = None


@dataclass
class ModelInfo:
    name: str
    estimator: Any
    family: str
    need_scale: bool = False
    available: bool = True
    note: str = ""


def get_regression_models(random_state: int = 42) -> Dict[str, ModelInfo]:
    models: Dict[str, ModelInfo] = {
        "LinearRegression": ModelInfo("LinearRegression", LinearRegression(), "Linear", True),
        "Ridge": ModelInfo("Ridge", Ridge(random_state=random_state), "Linear", True),
        "Lasso": ModelInfo("Lasso", Lasso(random_state=random_state, max_iter=20000), "Linear", True),
        "ElasticNet": ModelInfo("ElasticNet", ElasticNet(random_state=random_state, max_iter=20000), "Linear", True),
        "BayesianRidge": ModelInfo("BayesianRidge", BayesianRidge(), "Linear", True),
        "HuberRegressor": ModelInfo("HuberRegressor", HuberRegressor(max_iter=2000), "Linear", True),
        "SGDRegressor": ModelInfo("SGDRegressor", SGDRegressor(random_state=random_state, max_iter=5000, tol=1e-3), "Linear", True),
        "PassiveAggressiveRegressor": ModelInfo("PassiveAggressiveRegressor", PassiveAggressiveRegressor(random_state=random_state, max_iter=5000, tol=1e-3), "Linear", True),
        "Lars": ModelInfo("Lars", Lars(), "Linear", True),
        "LassoLars": ModelInfo("LassoLars", LassoLars(), "Linear", True),
        "OrthogonalMatchingPursuit": ModelInfo("OrthogonalMatchingPursuit", OrthogonalMatchingPursuit(), "Linear", True),
        "KNeighborsRegressor": ModelInfo("KNeighborsRegressor", KNeighborsRegressor(), "Kernel/Distance", True),
        "LinearSVR": ModelInfo("LinearSVR", LinearSVR(random_state=random_state, max_iter=10000), "Kernel/Distance", True),
        "SVR_RBF": ModelInfo("SVR_RBF", SVR(kernel="rbf"), "Kernel/Distance", True),
        "NuSVR_RBF": ModelInfo("NuSVR_RBF", NuSVR(kernel="rbf"), "Kernel/Distance", True),
        "KernelRidge_RBF": ModelInfo("KernelRidge_RBF", KernelRidge(kernel="rbf"), "Kernel/Distance", True),
        "DecisionTreeRegressor": ModelInfo("DecisionTreeRegressor", DecisionTreeRegressor(random_state=random_state), "Tree", False),
        "RandomForestRegressor": ModelInfo("RandomForestRegressor", RandomForestRegressor(n_estimators=300, random_state=random_state, n_jobs=-1), "Tree/Ensemble", False),
        "ExtraTreesRegressor": ModelInfo("ExtraTreesRegressor", ExtraTreesRegressor(n_estimators=300, random_state=random_state, n_jobs=-1), "Tree/Ensemble", False),
        "GradientBoostingRegressor": ModelInfo("GradientBoostingRegressor", GradientBoostingRegressor(random_state=random_state), "Boosting", False),
        "AdaBoostRegressor": ModelInfo("AdaBoostRegressor", AdaBoostRegressor(random_state=random_state), "Boosting", False),
        "BaggingRegressor": ModelInfo("BaggingRegressor", BaggingRegressor(random_state=random_state, n_estimators=100, n_jobs=-1), "Ensemble", False),
        "HistGradientBoostingRegressor": ModelInfo("HistGradientBoostingRegressor", HistGradientBoostingRegressor(random_state=random_state), "Boosting", False),
        "MLPRegressor": ModelInfo("MLPRegressor", MLPRegressor(random_state=random_state, max_iter=800, early_stopping=True), "Neural Network", True),
    }
    if XGBRegressor is not None:
        models["XGBRegressor"] = ModelInfo(
            "XGBRegressor",
            XGBRegressor(
                n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.85,
                colsample_bytree=0.85, objective="reg:squarederror", random_state=random_state,
                n_jobs=-1, verbosity=0,
            ),
            "Boosting", False,
        )
    if LGBMRegressor is not None:
        models["LGBMRegressor"] = ModelInfo(
            "LGBMRegressor",
            LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=random_state, n_jobs=-1, verbose=-1),
            "Boosting", False,
        )
    if CatBoostRegressor is not None:
        models["CatBoostRegressor"] = ModelInfo(
            "CatBoostRegressor",
            CatBoostRegressor(iterations=500, learning_rate=0.05, depth=6, loss_function="RMSE", random_seed=random_state, verbose=False),
            "Boosting", False,
        )
    return models


def get_parameter_space(model_name: str) -> Dict[str, Any]:
    p = lambda name: f"model__{name}"
    spaces: Dict[str, Dict[str, Any]] = {
        "Ridge": {p("alpha"): np.logspace(-4, 4, 20)},
        "Lasso": {p("alpha"): np.logspace(-5, 1, 20)},
        "ElasticNet": {p("alpha"): np.logspace(-5, 1, 20), p("l1_ratio"): np.linspace(0.05, 0.95, 10)},
        "BayesianRidge": {p("alpha_1"): np.logspace(-8, -4, 5), p("lambda_1"): np.logspace(-8, -4, 5)},
        "HuberRegressor": {p("epsilon"): [1.1, 1.25, 1.35, 1.5, 1.75, 2.0], p("alpha"): np.logspace(-5, 0, 12)},
        "KNeighborsRegressor": {p("n_neighbors"): list(range(3, 21)), p("weights"): ["uniform", "distance"], p("p"): [1, 2]},
        "LinearSVR": {p("C"): np.logspace(-3, 3, 15), p("epsilon"): np.logspace(-3, 1, 10)},
        "SVR_RBF": {p("C"): np.logspace(-2, 3, 15), p("epsilon"): np.logspace(-3, 1, 10), p("gamma"): ["scale", "auto"]},
        "NuSVR_RBF": {p("C"): np.logspace(-2, 3, 15), p("nu"): np.linspace(0.1, 0.9, 9), p("gamma"): ["scale", "auto"]},
        "KernelRidge_RBF": {p("alpha"): np.logspace(-4, 2, 12), p("gamma"): np.logspace(-5, 1, 12)},
        "DecisionTreeRegressor": {p("max_depth"): [None, 3, 5, 8, 12, 16], p("min_samples_leaf"): [1, 2, 4, 8]},
        "RandomForestRegressor": {p("n_estimators"): [200, 300, 500], p("max_depth"): [None, 6, 10, 16], p("min_samples_leaf"): [1, 2, 4]},
        "ExtraTreesRegressor": {p("n_estimators"): [200, 300, 500], p("max_depth"): [None, 6, 10, 16], p("min_samples_leaf"): [1, 2, 4]},
        "GradientBoostingRegressor": {p("n_estimators"): [100, 200, 400], p("learning_rate"): [0.01, 0.03, 0.05, 0.1], p("max_depth"): [2, 3, 4]},
        "AdaBoostRegressor": {p("n_estimators"): [50, 100, 200, 300], p("learning_rate"): [0.01, 0.05, 0.1, 0.5, 1.0]},
        "BaggingRegressor": {p("n_estimators"): [50, 100, 200], p("max_samples"): [0.5, 0.75, 1.0], p("max_features"): [0.5, 0.75, 1.0]},
        "HistGradientBoostingRegressor": {p("max_iter"): [100, 200, 400], p("learning_rate"): [0.01, 0.03, 0.05, 0.1], p("max_leaf_nodes"): [15, 31, 63]},
        "MLPRegressor": {p("hidden_layer_sizes"): [(64,), (128,), (64, 32), (128, 64)], p("alpha"): np.logspace(-5, -1, 8), p("learning_rate_init"): [1e-4, 3e-4, 1e-3]},
        "XGBRegressor": {p("n_estimators"): [200, 400, 600], p("max_depth"): [3, 4, 5, 6], p("learning_rate"): [0.01, 0.03, 0.05, 0.08], p("subsample"): [0.7, 0.85, 1.0]},
        "LGBMRegressor": {p("n_estimators"): [200, 400, 600], p("num_leaves"): [15, 31, 63], p("learning_rate"): [0.01, 0.03, 0.05, 0.08], p("subsample"): [0.7, 0.85, 1.0]},
        "CatBoostRegressor": {p("iterations"): [300, 500, 800], p("depth"): [4, 6, 8], p("learning_rate"): [0.01, 0.03, 0.05, 0.08], p("l2_leaf_reg"): [1, 3, 5, 7]},
    }
    return spaces.get(model_name, {})
