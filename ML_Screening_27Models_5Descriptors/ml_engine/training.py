from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Callable, Optional, List
import json
import warnings
import numpy as np
import pandas as pd
from joblib import dump, load

from sklearn.model_selection import KFold, cross_validate, RandomizedSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, make_scorer
from sklearn.base import clone

from .data_cleaning import clean_dataset
from .descriptors import compute_descriptor_matrix
from .models import get_regression_models, get_parameter_space
from .pipelines import make_regression_pipeline
from .splitting import random_split_indices, scaffold_split_indices
from .plots import plot_pred_vs_exp, plot_top_models
from .analysis import native_or_permutation_importance, shap_summary, y_randomization, applicability_domain

warnings.filterwarnings("ignore")

ProgressFn = Optional[Callable[[str, int], None]]


def _progress(cb: ProgressFn, message: str, pct: int):
    if cb:
        cb(message, pct)


def _rmse_value(y_true, y_pred) -> float:
    """Version-compatible RMSE.

    Newer scikit-learn releases removed the `squared` keyword from
    mean_squared_error(), while older code often used squared=False.
    Computing sqrt(MSE) directly works across scikit-learn versions.
    """
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _regression_metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": _rmse_value(y_true, y_pred),
        "R": float(np.corrcoef(y_true, y_pred)[0, 1]) if len(y_true) > 1 else np.nan,
    }


def _cv_metrics(pipe, X_train, y_train, cv_folds: int, random_state: int):
    n_train = len(y_train)
    if n_train < 2:
        raise ValueError("Training set has fewer than 2 samples; cross-validation is impossible.")
    cv_folds = max(2, min(int(cv_folds), int(n_train)))
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    rmse_scorer = make_scorer(_rmse_value, greater_is_better=False)
    scoring = {"R2": "r2", "MAE": "neg_mean_absolute_error", "RMSE": rmse_scorer}
    scores = cross_validate(pipe, X_train, y_train, scoring=scoring, cv=cv, n_jobs=1, error_score=np.nan)
    return {
        "cv_R2": float(np.nanmean(scores["test_R2"])),
        "cv_R2_std": float(np.nanstd(scores["test_R2"])),
        "cv_MAE": float(-np.nanmean(scores["test_MAE"])),
        "cv_RMSE": float(-np.nanmean(scores["test_RMSE"])),
        "cv_folds_used": int(cv_folds),
    }


def _select_models(mode: str, requested: List[str], registry: Dict[str, Any]) -> List[str]:
    if requested:
        return [m for m in requested if m in registry]
    fast = ["Ridge", "ElasticNet", "RandomForestRegressor", "ExtraTreesRegressor", "GradientBoostingRegressor", "CatBoostRegressor", "XGBRegressor"]
    standard = [
        "LinearRegression", "Ridge", "Lasso", "ElasticNet", "BayesianRidge", "KNeighborsRegressor",
        "SVR_RBF", "KernelRidge_RBF", "RandomForestRegressor", "ExtraTreesRegressor",
        "GradientBoostingRegressor", "HistGradientBoostingRegressor", "MLPRegressor",
        "XGBRegressor", "LGBMRegressor", "CatBoostRegressor",
    ]
    if mode == "fast":
        return [m for m in fast if m in registry]
    if mode == "full":
        return list(registry.keys())
    return [m for m in standard if m in registry]


def _ok_rows_with_metrics(df: pd.DataFrame, required: Optional[List[str]] = None) -> pd.DataFrame:
    """Return successful rows that contain usable numeric metrics.

    This guards the workflow against KeyError such as 'test_MAE' when all models fail
    or when a model fails after CV but before independent-test prediction.
    """
    if df is None or df.empty or "status" not in df.columns:
        return pd.DataFrame()
    out = df[df["status"].astype(str).str.lower().eq("ok")].copy()
    if out.empty:
        return out
    required = required or []
    for col in required:
        if col not in out.columns:
            return pd.DataFrame()
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if required:
        out = out.dropna(subset=required)
    return out


def _sort_final_table(df: pd.DataFrame, primary_candidates: List[str]) -> pd.DataFrame:
    """Sort candidate rows without assuming test_MAE is always present."""
    if df.empty:
        return df
    primary = None
    for c in primary_candidates:
        if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().any():
            primary = c
            break
    if primary is None:
        raise ValueError("No usable CV metric was found for final model selection.")

    df = df.copy()
    df[primary] = pd.to_numeric(df[primary], errors="coerce")
    df = df.dropna(subset=[primary])
    if df.empty:
        return df

    sort_cols = [primary]
    ascending = [False]
    # Prefer independent-test MAE only as a tie-breaker if it exists.
    # Otherwise use CV MAE; otherwise sort by primary metric alone.
    if "test_MAE" in df.columns and pd.to_numeric(df["test_MAE"], errors="coerce").notna().any():
        df["test_MAE"] = pd.to_numeric(df["test_MAE"], errors="coerce")
        sort_cols.append("test_MAE")
        ascending.append(True)
    elif "cv_MAE" in df.columns and pd.to_numeric(df["cv_MAE"], errors="coerce").notna().any():
        df["cv_MAE"] = pd.to_numeric(df["cv_MAE"], errors="coerce")
        sort_cols.append("cv_MAE")
        ascending.append(True)
    return df.sort_values(sort_cols, ascending=ascending)


def _failure_message(baseline_df: pd.DataFrame, tuned_df: Optional[pd.DataFrame] = None) -> str:
    pieces = [
        "No model produced a complete valid result. Please check the dataset and selected options.",
        "Common causes: too few valid molecules, non-numeric target values, too many CV folds for the sample size, descriptor calculation failure, or all selected optional models being unavailable.",
    ]
    if baseline_df is not None and not baseline_df.empty and "error" in baseline_df.columns:
        errs = baseline_df.loc[baseline_df["error"].notna(), ["descriptor", "model", "error"]].head(8)
        if not errs.empty:
            pieces.append("First baseline errors:")
            for _, r in errs.iterrows():
                pieces.append(f"- {r.get('descriptor')} + {r.get('model')}: {r.get('error')}")
    if tuned_df is not None and not tuned_df.empty and "error" in tuned_df.columns:
        errs = tuned_df.loc[tuned_df["error"].notna(), ["descriptor", "model", "error"]].head(5)
        if not errs.empty:
            pieces.append("First tuning errors:")
            for _, r in errs.iterrows():
                pieces.append(f"- {r.get('descriptor')} + {r.get('model')}: {r.get('error')}")
    return "\n".join(pieces)


def run_workflow(config: Dict[str, Any], csv_path: Path, outdir: Path, progress_callback: ProgressFn = None) -> Dict[str, Any]:
    outdir.mkdir(parents=True, exist_ok=True)
    figures_dir = outdir / "figures"
    figures_dir.mkdir(exist_ok=True)
    _progress(progress_callback, "Reading uploaded dataset", 3)
    df_raw = pd.read_csv(csv_path)

    smiles_col = config["smiles_col"]
    target_col = config["target_col"]
    id_col = config.get("id_col") or None
    random_state = int(config.get("random_state", 42))
    test_size = float(config.get("test_size", 0.2))
    cv_folds = int(config.get("cv_folds", 5))

    _progress(progress_callback, "Cleaning and canonicalizing SMILES", 8)
    clean_df, cleaning_report = clean_dataset(
        df_raw,
        smiles_col=smiles_col,
        target_col=target_col,
        id_col=id_col,
        canonicalize=bool(config.get("canonicalize", True)),
        remove_invalid=bool(config.get("remove_invalid", True)),
        merge_duplicates=bool(config.get("merge_duplicates", True)),
    )
    if len(clean_df) < 5:
        raise ValueError(f"Only {len(clean_df)} valid molecules remain after cleaning. At least ~5 samples are required for a meaningful train/test workflow.")
    clean_df.to_csv(outdir / "cleaned_data.csv", index=False)
    y = clean_df[target_col].astype(float).values

    split_mode = config.get("split_mode", "random")
    if split_mode == "scaffold":
        _progress(progress_callback, "Creating Murcko scaffold split", 10)
        train_idx, test_idx, scaffold_report = scaffold_split_indices(clean_df, test_size=test_size, random_state=random_state)
        if not scaffold_report.empty:
            scaffold_report.to_csv(outdir / "scaffold_split_assignment.csv", index=False)
    else:
        _progress(progress_callback, "Creating random train/test split", 10)
        train_idx, test_idx = random_split_indices(len(clean_df), test_size=test_size, random_state=random_state)
    if len(train_idx) < 2 or len(test_idx) < 1:
        raise ValueError(f"Invalid split: train={len(train_idx)}, test={len(test_idx)}. Increase dataset size or reduce test size.")
    cv_folds = max(2, min(cv_folds, len(train_idx)))

    split_assignment = clean_df[["sample_id", "canonical_smiles", target_col]].copy()
    split_assignment["split"] = "train"
    split_assignment.loc[test_idx, "split"] = "test"
    split_assignment.to_csv(outdir / "main_split_assignment.csv", index=False)

    descriptors = config.get("descriptors") or ["RDKit2D", "MACCS", "Morgan2048", "AtomPair2048", "TopologicalTorsion2048"]
    registry = get_regression_models(random_state=random_state)
    selected_models = _select_models(config.get("model_mode", "standard"), config.get("models", []), registry)
    if not selected_models:
        raise ValueError("No valid models selected. Check optional package availability.")

    baseline_records = []
    fitted_baselines = {}
    descriptor_cache = {}

    total_jobs = max(1, len(descriptors) * len(selected_models))
    job_no = 0
    for descriptor in descriptors:
        _progress(progress_callback, f"Computing descriptor: {descriptor}", 12 + int(8 * job_no / total_jobs))
        X, feature_names = compute_descriptor_matrix(clean_df, descriptor)
        descriptor_cache[descriptor] = (X, feature_names)
        X_train = X.iloc[train_idx].reset_index(drop=True)
        X_test = X.iloc[test_idx].reset_index(drop=True)
        y_train = y[train_idx]
        y_test = y[test_idx]

        for model_name in selected_models:
            job_no += 1
            pct = 20 + int(35 * job_no / total_jobs)
            _progress(progress_callback, f"Baseline screening: {descriptor} + {model_name}", pct)
            model_info = registry[model_name]
            pipe = make_regression_pipeline(model_info)
            record = {"descriptor": descriptor, "model": model_name, "status": "ok"}
            try:
                record.update(_cv_metrics(pipe, X_train, y_train, cv_folds, random_state))
                pipe.fit(X_train, y_train)
                pred_train = pipe.predict(X_train)
                pred_test = pipe.predict(X_test)
                train_m = _regression_metrics(y_train, pred_train)
                test_m = _regression_metrics(y_test, pred_test)
                record.update({f"train_{k}": v for k, v in train_m.items()})
                record.update({f"test_{k}": v for k, v in test_m.items()})
                fitted_baselines[(descriptor, model_name)] = pipe
            except Exception as e:
                record.update({"status": "failed", "error": str(e)[:800]})
            baseline_records.append(record)

    baseline_df = pd.DataFrame(baseline_records)
    baseline_df.to_csv(outdir / "baseline_results.csv", index=False)
    ok_base_for_plot = _ok_rows_with_metrics(baseline_df)
    plot_top_models(ok_base_for_plot, "test_R2", figures_dir / "baseline_top20_test_R2.png")
    plot_top_models(ok_base_for_plot, "test_MAE", figures_dir / "baseline_top20_test_MAE.png")

    tuned_records = []
    fitted_tuned = {}
    run_tuning = bool(config.get("run_tuning", True))
    if run_tuning:
        _progress(progress_callback, "Selecting top candidates for hyperparameter tuning", 58)
        top_k = int(config.get("top_k_per_descriptor", 2))
        n_iter = int(config.get("n_iter", 20))
        ok_base = _ok_rows_with_metrics(baseline_df, required=["cv_R2"])
        if "cv_MAE" in ok_base.columns:
            ok_base = ok_base.sort_values(["descriptor", "cv_R2", "cv_MAE"], ascending=[True, False, True])
        elif not ok_base.empty:
            ok_base = ok_base.sort_values(["descriptor", "cv_R2"], ascending=[True, False])
        candidates = ok_base.groupby("descriptor", as_index=False).head(top_k) if not ok_base.empty else pd.DataFrame()
        total_tune = max(1, len(candidates))
        for n, (_, row) in enumerate(candidates.iterrows(), start=1):
            descriptor, model_name = row["descriptor"], row["model"]
            pct = 60 + int(18 * n / total_tune)
            _progress(progress_callback, f"Tuning: {descriptor} + {model_name}", pct)
            X, feature_names = descriptor_cache[descriptor]
            X_train = X.iloc[train_idx].reset_index(drop=True)
            X_test = X.iloc[test_idx].reset_index(drop=True)
            y_train = y[train_idx]
            y_test = y[test_idx]
            pipe = make_regression_pipeline(registry[model_name])
            params = get_parameter_space(model_name)
            record = {"descriptor": descriptor, "model": model_name, "status": "ok", "tuned": bool(params)}
            try:
                if params:
                    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
                    search = RandomizedSearchCV(
                        pipe, params, n_iter=max(1, int(n_iter)), scoring="r2", cv=cv,
                        random_state=random_state, n_jobs=1, error_score=np.nan, refit=True,
                    )
                    search.fit(X_train, y_train)
                    best_pipe = search.best_estimator_
                    record["best_cv_R2"] = float(search.best_score_)
                    record["best_params"] = json.dumps(search.best_params_, default=str, ensure_ascii=False)
                    pd.DataFrame(search.cv_results_).to_csv(outdir / f"cv_search_{descriptor}__{model_name}.csv", index=False)
                else:
                    best_pipe = pipe.fit(X_train, y_train)
                    record.update(_cv_metrics(pipe, X_train, y_train, cv_folds, random_state))
                    record["best_cv_R2"] = record.get("cv_R2", np.nan)
                    record["best_params"] = "{}"
                pred_train = best_pipe.predict(X_train)
                pred_test = best_pipe.predict(X_test)
                train_m = _regression_metrics(y_train, pred_train)
                test_m = _regression_metrics(y_test, pred_test)
                record.update({f"train_{k}": v for k, v in train_m.items()})
                record.update({f"test_{k}": v for k, v in test_m.items()})
                fitted_tuned[(descriptor, model_name)] = best_pipe
            except Exception as e:
                record.update({"status": "failed", "error": str(e)[:800]})
            tuned_records.append(record)

    tuned_df = pd.DataFrame(tuned_records)
    if len(tuned_df):
        tuned_df.to_csv(outdir / "tuned_results.csv", index=False)
        ok_tuned_for_plot = _ok_rows_with_metrics(tuned_df)
        plot_top_models(ok_tuned_for_plot, "test_R2", figures_dir / "tuned_top20_test_R2.png")
        plot_top_models(ok_tuned_for_plot, "test_MAE", figures_dir / "tuned_top20_test_MAE.png")

    _progress(progress_callback, "Selecting final model by cross-validated performance", 80)
    tuned_ok = _ok_rows_with_metrics(tuned_df, required=[])
    tuned_ok = _sort_final_table(tuned_ok, ["best_cv_R2", "cv_R2"]) if not tuned_ok.empty else tuned_ok
    if not tuned_ok.empty:
        final_row = tuned_ok.iloc[0]
        final_key = (final_row["descriptor"], final_row["model"])
        if final_key not in fitted_tuned:
            raise ValueError("The selected tuned model was not found in memory; please rerun the workflow.")
        final_pipe = fitted_tuned[final_key]
    else:
        baseline_ok = _ok_rows_with_metrics(baseline_df, required=[])
        baseline_ok = _sort_final_table(baseline_ok, ["cv_R2"]) if not baseline_ok.empty else baseline_ok
        if baseline_ok.empty:
            raise ValueError(_failure_message(baseline_df, tuned_df))
        final_row = baseline_ok.iloc[0]
        final_key = (final_row["descriptor"], final_row["model"])
        if final_key not in fitted_baselines:
            raise ValueError("The selected baseline model was not found in memory; please rerun the workflow.")
        final_pipe = fitted_baselines[final_key]

    final_descriptor = str(final_row["descriptor"])
    final_model = str(final_row["model"])
    X_final, final_feature_names = descriptor_cache[final_descriptor]
    X_train = X_final.iloc[train_idx].reset_index(drop=True)
    X_test = X_final.iloc[test_idx].reset_index(drop=True)
    y_train = y[train_idx]
    y_test = y[test_idx]
    pred_train = final_pipe.predict(X_train)
    pred_test = final_pipe.predict(X_test)
    test_metrics = _regression_metrics(y_test, pred_test)
    train_metrics = _regression_metrics(y_train, pred_train)

    pred_df = pd.DataFrame({
        "sample_id": clean_df.iloc[test_idx]["sample_id"].values,
        "canonical_smiles": clean_df.iloc[test_idx]["canonical_smiles"].values,
        f"experimental_{target_col}": y_test,
        f"predicted_{target_col}": pred_test,
        "absolute_error": np.abs(y_test - pred_test),
    })
    pred_df.to_csv(outdir / "test_set_predictions.csv", index=False)

    pred_fig = figures_dir / "best_model_pred_vs_exp.png"
    plot_pred_vs_exp(y_train, pred_train, y_test, pred_test, target_col, pred_fig)

    model_path = outdir / f"best_model_{final_descriptor}_{final_model}.joblib"
    dump(final_pipe, model_path)
    metadata = {
        "target_col": target_col,
        "smiles_col": smiles_col,
        "descriptor": final_descriptor,
        "model": final_model,
        "model_file": model_path.name,
        "feature_names": final_feature_names,
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "selection_rule": "Highest CV R2; independent test metrics reported after model selection.",
    }
    (outdir / "model_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    figure_files = [pred_fig.name, "baseline_top20_test_R2.png", "baseline_top20_test_MAE.png"]
    if (figures_dir / "tuned_top20_test_R2.png").exists():
        figure_files.extend(["tuned_top20_test_R2.png", "tuned_top20_test_MAE.png"])

    analyses = {}
    _progress(progress_callback, "Running optional interpretation and validation modules", 86)
    analysis_cfg = config.get("analysis", {})
    if analysis_cfg.get("feature_importance", True):
        p = native_or_permutation_importance(final_pipe, X_test, y_test, final_feature_names, figures_dir, random_state)
        if p:
            figure_files.append(p.name)
            analyses["feature_importance"] = p.name
    if analysis_cfg.get("shap", False):
        p = shap_summary(final_pipe, X_test, final_feature_names, figures_dir)
        if p:
            figure_files.append(p.name)
            analyses["shap"] = p.name
    if analysis_cfg.get("y_randomization", False):
        analyses["y_randomization"] = y_randomization(final_pipe, X_train, y_train, cv_folds, int(config.get("y_randomization_times", 20)), figures_dir, random_state)
        figure_files.append(analyses["y_randomization"]["figure"])
    if analysis_cfg.get("applicability_domain", True):
        analyses["applicability_domain"] = applicability_domain(final_pipe, X_train, y_train, X_test, y_test, pred_test, figures_dir)
        figure_files.append(analyses["applicability_domain"]["figure"])

    if analysis_cfg.get("scaffold_validation", False) and split_mode != "scaffold":
        try:
            _progress(progress_callback, "Running additional scaffold split validation", 92)
            sc_train, sc_test, sc_report = scaffold_split_indices(clean_df, test_size=test_size, random_state=random_state)
            if not sc_report.empty:
                sc_report.to_csv(outdir / "additional_scaffold_split_assignment.csv", index=False)
            sc_pipe = clone(final_pipe)
            sc_X_train = X_final.iloc[sc_train].reset_index(drop=True)
            sc_X_test = X_final.iloc[sc_test].reset_index(drop=True)
            sc_y_train = y[sc_train]
            sc_y_test = y[sc_test]
            sc_pipe.fit(sc_X_train, sc_y_train)
            sc_pred_train = sc_pipe.predict(sc_X_train)
            sc_pred_test = sc_pipe.predict(sc_X_test)
            sc_fig = figures_dir / "scaffold_split_validation.png"
            plot_pred_vs_exp(sc_y_train, sc_pred_train, sc_y_test, sc_pred_test, target_col, sc_fig)
            figure_files.append(sc_fig.name)
            analyses["scaffold_validation"] = {
                "train_size": int(len(sc_train)),
                "test_size": int(len(sc_test)),
                **{f"test_{k}": v for k, v in _regression_metrics(sc_y_test, sc_pred_test).items()},
                "figure": sc_fig.name,
            }
        except Exception as e:
            analyses["scaffold_validation_error"] = str(e)[:800]

    summary = {
        "status": "completed",
        "cleaning_report": cleaning_report.as_dict(),
        "best_descriptor": final_descriptor,
        "best_model": final_model,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "baseline_results": "baseline_results.csv",
        "tuned_results": "tuned_results.csv" if len(tuned_df) else None,
        "test_predictions": "test_set_predictions.csv",
        "model_file": model_path.name,
        "figures": list(dict.fromkeys([f for f in figure_files if (figures_dir / f).exists()])),
        "analyses": analyses,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(outdir / "summary.txt", "w", encoding="utf-8") as f:
        f.write(f"Best descriptor: {final_descriptor}\n")
        f.write(f"Best model: {final_model}\n")
        f.write(f"Train metrics: {train_metrics}\n")
        f.write(f"Test metrics: {test_metrics}\n")
        f.write(f"Cleaning report: {cleaning_report.as_dict()}\n")
    _progress(progress_callback, "Workflow completed", 100)
    return summary


def predict_external(model_dir: Path, external_csv: Path, smiles_col: str) -> Path:
    metadata = json.loads((model_dir / "model_metadata.json").read_text(encoding="utf-8"))
    pipe = load(model_dir / metadata["model_file"])
    df = pd.read_csv(external_csv)
    if smiles_col not in df.columns:
        raise ValueError(f"SMILES column '{smiles_col}' not found in external CSV.")
    tmp = df.copy()
    tmp["__target__"] = 0.0
    clean_df, report = clean_dataset(tmp, smiles_col=smiles_col, target_col="__target__", canonicalize=True, remove_invalid=True, merge_duplicates=False)
    X, _ = compute_descriptor_matrix(clean_df, metadata["descriptor"])
    pred = pipe.predict(X)
    out = clean_df[["sample_id", "original_smiles", "canonical_smiles"]].copy()
    out[f"predicted_{metadata['target_col']}"] = pred
    out_path = model_dir / "external_predictions.csv"
    out.to_csv(out_path, index=False)
    return out_path
