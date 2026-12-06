from __future__ import annotations

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler


def make_regression_pipeline(model_info):
    steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("variance", VarianceThreshold(threshold=0.0)),
    ]
    if model_info.need_scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", clone(model_info.estimator)))
    return Pipeline(steps)


def transformed_feature_names(pipeline, original_feature_names):
    names = list(original_feature_names)
    if "variance" in pipeline.named_steps:
        mask = pipeline.named_steps["variance"].get_support()
        names = [n for n, keep in zip(names, mask) if keep]
    return names
