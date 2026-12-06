from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List, Optional
import json
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .pipelines import transformed_feature_names
from .plots import plot_feature_importance, plot_y_randomization, plot_ad


def native_or_permutation_importance(pipeline, X_test, y_test, feature_names: List[str], outdir: Path, random_state: int = 42) -> Optional[Path]:
    model = pipeline.named_steps.get("model")
    out_path = outdir / "best_model_feature_importance_top20.png"
    names = transformed_feature_names(pipeline, feature_names)
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_)
        plot_feature_importance(names, vals, out_path)
        return out_path
    try:
        r = permutation_importance(pipeline, X_test, y_test, n_repeats=8, random_state=random_state, n_jobs=1)
        plot_feature_importance(feature_names, r.importances_mean, out_path)
        return out_path
    except Exception:
        return None


def shap_summary(pipeline, X_test, feature_names: List[str], outdir: Path) -> Optional[Path]:
    try:
        import shap
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    try:
        preprocess = pipeline[:-1]
        model = pipeline.named_steps["model"]
        Xt = preprocess.transform(X_test)
        names = transformed_feature_names(pipeline, feature_names)
        if Xt.shape[0] > 250:
            Xt_show = Xt[:250]
        else:
            Xt_show = Xt
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(Xt_show)
        out_path = outdir / "best_model_shap_summary.png"
        shap.summary_plot(shap_values, Xt_show, feature_names=names, show=False, max_display=20)
        plt.tight_layout()
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()
        return out_path
    except Exception:
        return None


def y_randomization(pipeline, X_train, y_train, cv_folds: int, n_times: int, outdir: Path, random_state: int = 42) -> Dict[str, Any]:
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    real = float(np.mean(cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="r2", n_jobs=1)))
    rng = np.random.default_rng(random_state)
    scores = []
    for _ in range(n_times):
        y_perm = rng.permutation(y_train)
        try:
            s = np.mean(cross_val_score(pipeline, X_train, y_perm, cv=cv, scoring="r2", n_jobs=1))
            scores.append(float(s))
        except Exception:
            scores.append(np.nan)
    scores = [s for s in scores if np.isfinite(s)]
    out_path = outdir / "y_randomization_test.png"
    plot_y_randomization(real, scores, out_path)
    df = pd.DataFrame({"randomized_cv_R2": scores})
    df.to_csv(outdir / "y_randomization_scores.csv", index=False)
    return {"real_cv_R2": real, "random_mean_cv_R2": float(np.mean(scores)) if scores else None, "figure": out_path.name}


def applicability_domain(pipeline, X_train, y_train, X_test, y_test, pred_test, outdir: Path, n_neighbors: int = 5) -> Dict[str, Any]:
    try:
        preprocess = pipeline[:-1]
        Xt_train = preprocess.transform(X_train)
        Xt_test = preprocess.transform(X_test)
    except Exception:
        Xt_train = np.nan_to_num(np.asarray(X_train), nan=0.0, posinf=0.0, neginf=0.0)
        Xt_test = np.nan_to_num(np.asarray(X_test), nan=0.0, posinf=0.0, neginf=0.0)
    k = min(n_neighbors, max(1, Xt_train.shape[0]))
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(Xt_train)
    train_dist, _ = nn.kneighbors(Xt_train)
    test_dist, _ = nn.kneighbors(Xt_test)
    train_mean = train_dist.mean(axis=1)
    test_mean = test_dist.mean(axis=1)
    threshold = float(np.percentile(train_mean, 95))
    abs_error = np.abs(np.asarray(y_test) - np.asarray(pred_test))
    status = np.where(test_mean <= threshold, "inside", "outside")
    out_df = pd.DataFrame({
        "mean_knn_distance": test_mean,
        "absolute_error": abs_error,
        "AD_status": status,
    })
    out_df.to_csv(outdir / "test_set_applicability_domain.csv", index=False)
    fig_path = outdir / "applicability_domain_distance_error.png"
    plot_ad(test_mean, abs_error, threshold, fig_path)
    inside = out_df["AD_status"] == "inside"
    return {
        "threshold": threshold,
        "inside_n": int(inside.sum()),
        "outside_n": int((~inside).sum()),
        "inside_MAE": float(out_df.loc[inside, "absolute_error"].mean()) if inside.any() else None,
        "outside_MAE": float(out_df.loc[~inside, "absolute_error"].mean()) if (~inside).any() else None,
        "figure": fig_path.name,
    }
