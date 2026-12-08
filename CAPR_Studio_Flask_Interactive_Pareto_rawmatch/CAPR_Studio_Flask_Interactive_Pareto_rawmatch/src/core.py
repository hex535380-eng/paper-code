from __future__ import annotations

import json
import math
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


OP_FUNCS = {
    ">=": lambda x, t: x >= t,
    ">": lambda x, t: x > t,
    "<=": lambda x, t: x <= t,
    "<": lambda x, t: x < t,
    "==": lambda x, t: x == t,
}


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def slug(text: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(text))
    while "__" in safe:
        safe = safe.replace("__", "_")
    return safe.strip("_") or "run"


def robust_bounds(x: Iterable[float], q_low: float = 0.05, q_high: float = 0.95) -> Tuple[float, float]:
    arr = pd.to_numeric(pd.Series(x), errors="coerce").astype(float).to_numpy()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 1.0
    lo = float(np.nanquantile(arr, q_low))
    hi = float(np.nanquantile(arr, q_high))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.nanmin(arr))
        hi = float(np.nanmax(arr))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        hi = lo + 1.0
    return lo, hi


def robust_norm(x: Iterable[float], direction: str = "max", q_low: float = 0.05, q_high: float = 0.95) -> np.ndarray:
    arr = pd.to_numeric(pd.Series(x), errors="coerce").astype(float).to_numpy()
    lo, hi = robust_bounds(arr, q_low=q_low, q_high=q_high)
    if hi <= lo:
        z = np.zeros_like(arr, dtype=float)
    elif direction == "max":
        z = (arr - lo) / (hi - lo)
    else:
        z = (hi - arr) / (hi - lo)
    return np.clip(np.nan_to_num(z, nan=0.0, posinf=1.0, neginf=0.0), 0, 1)


def norm01(x: Iterable[float], direction: str = "max") -> np.ndarray:
    arr = pd.to_numeric(pd.Series(x), errors="coerce").astype(float).to_numpy()
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return np.zeros_like(arr, dtype=float)
    lo = float(np.nanmin(valid))
    hi = float(np.nanmax(valid))
    if hi <= lo:
        z = np.zeros_like(arr, dtype=float)
    elif direction == "max":
        z = (arr - lo) / (hi - lo)
    else:
        z = (hi - arr) / (hi - lo)
    return np.clip(np.nan_to_num(z, nan=0.0, posinf=1.0, neginf=0.0), 0, 1)


def validate_config_columns(df: pd.DataFrame, config: Dict[str, Any]) -> List[str]:
    required = []
    main = config["main_objective"]["column"]
    aux = config["aux_objective"]["column"]
    required.extend([main, aux])
    for con in config.get("constraints", []):
        required.append(con["column"])
    for optional in [config.get("name_col"), config.get("smiles_col")]:
        if optional:
            required.append(optional)
    missing = [c for c in dict.fromkeys(required) if c not in df.columns]
    return missing


def coerce_numeric_columns(df: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    cols = [config["main_objective"]["column"], config["aux_objective"]["column"]]
    cols += [con["column"] for con in config.get("constraints", [])]
    for c in dict.fromkeys(cols):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=list(dict.fromkeys(cols))).reset_index(drop=True)
    return out


def apply_constraints(df: pd.DataFrame, constraints: List[Dict[str, Any]]) -> pd.Series:
    if not constraints:
        return pd.Series(True, index=df.index)
    mask = pd.Series(True, index=df.index)
    for con in constraints:
        col = con["column"]
        op = con.get("op", ">=")
        thr = float(con["threshold"])
        if op not in OP_FUNCS:
            raise ValueError(f"Unsupported constraint operator: {op}")
        mask &= OP_FUNCS[op](df[col].astype(float), thr)
    return mask


def pareto_mask_from_utilities(z_aux: np.ndarray, z_main: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return nondominated mask for two utility objectives where both are maximized.

    Vectorized implementation: sort by auxiliary utility descending and main utility
    descending; a point is kept if its main utility exceeds every previous point.
    """
    z_aux = np.asarray(z_aux, dtype=float)
    z_main = np.asarray(z_main, dtype=float)
    n = len(z_main)
    if n == 0:
        return np.array([], dtype=bool)
    order = np.lexsort((-z_main, -z_aux))
    zm = z_main[order]
    prev_best = np.empty(n, dtype=float)
    prev_best[0] = -np.inf
    if n > 1:
        prev_best[1:] = np.maximum.accumulate(zm[:-1])
    keep_sorted = zm > prev_best + eps
    out = np.zeros(n, dtype=bool)
    out[order[keep_sorted]] = True
    return out


def pareto_layers_from_utilities(z_aux: np.ndarray, z_main: np.ndarray) -> np.ndarray:
    n = len(z_main)
    layers = np.zeros(n, dtype=int)
    active = np.ones(n, dtype=bool)
    layer = 1
    while active.any():
        idx = np.where(active)[0]
        pf_local = pareto_mask_from_utilities(z_aux[idx], z_main[idx])
        members = idx[pf_local]
        if members.size == 0:
            # Defensive fallback: assign remaining points to current layer.
            layers[idx] = layer
            break
        layers[members] = layer
        active[members] = False
        layer += 1
        if layer > n + 1:
            raise RuntimeError("Pareto layering did not converge.")
    return layers


def oriented_raw_values(df: pd.DataFrame, main_col: str, main_dir: str, aux_col: str, aux_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return raw objective values transformed only by direction.

    No scaling, robust clipping or normalization is used here. This keeps the
    Pareto front identical to the manuscript scripts: lower-is-better variables
    are sign-flipped, higher-is-better variables are left unchanged.
    """
    main = pd.to_numeric(df[main_col], errors="coerce").astype(float).to_numpy()
    aux = pd.to_numeric(df[aux_col], errors="coerce").astype(float).to_numpy()
    main_o = main if main_dir == "max" else -main
    aux_o = aux if aux_dir == "max" else -aux
    return aux_o, main_o


def pareto_mask_raw_pairwise(df: pd.DataFrame, main_col: str, main_dir: str, aux_col: str, aux_dir: str, eps: float = 1e-12) -> np.ndarray:
    """Pairwise 2D nondominated mask on raw objective values.

    This matches the Case 1 explicit dominance logic and preserves exact ties:
    a point is removed only if another point is at least as good in both
    direction-oriented objectives and strictly better in at least one.
    """
    aux_o, main_o = oriented_raw_values(df, main_col, main_dir, aux_col, aux_dir)
    vals = np.column_stack([aux_o, main_o])
    n = len(vals)
    out = np.ones(n, dtype=bool)
    for i in range(n):
        vi = vals[i]
        dominated = ((vals >= vi - eps).all(axis=1) & (vals > vi + eps).any(axis=1))
        dominated[i] = False
        if dominated.any():
            out[i] = False
    return out


def pareto_mask_raw_scan(df: pd.DataFrame, main_col: str, main_dir: str, aux_col: str, aux_dir: str, eps: float = 1e-12) -> np.ndarray:
    """Sort-scan 2D nondominated mask on raw objective values.

    This matches the Case 2 / Case 3 scripts: sort the auxiliary objective in
    the favourable direction and keep only points that improve the main
    objective beyond the previous best value. This deterministic rule removes
    duplicate/flat points in the same way as the manuscript code.
    """
    aux_o, main_o = oriented_raw_values(df, main_col, main_dir, aux_col, aux_dir)
    n = len(main_o)
    if n == 0:
        return np.array([], dtype=bool)
    # Equivalent to: auxiliary best first, main best first, stable tie handling.
    order = np.lexsort((-main_o, -aux_o))
    main_sorted = main_o[order]
    prev_best = np.empty(n, dtype=float)
    prev_best[0] = -np.inf
    if n > 1:
        prev_best[1:] = np.maximum.accumulate(main_sorted[:-1])
    keep_sorted = main_sorted > prev_best + eps
    out = np.zeros(n, dtype=bool)
    out[order[keep_sorted]] = True
    return out


def pareto_algorithm_for_config(config: Dict[str, Any]) -> str:
    """Case-faithful default; custom data follow the Case 2/3 scan rule."""
    return "pairwise" if config.get("id") == "case1" else "scan"


def pareto_mask_raw(df: pd.DataFrame, config: Dict[str, Any], *, main_col: str | None = None, main_dir: str | None = None, aux_col: str | None = None, aux_dir: str | None = None) -> np.ndarray:
    main_col = main_col or config["main_objective"]["column"]
    main_dir = main_dir or config["main_objective"].get("direction", "max")
    aux_col = aux_col or config["aux_objective"]["column"]
    aux_dir = aux_dir or config["aux_objective"].get("direction", "min")
    if pareto_algorithm_for_config(config) == "pairwise":
        return pareto_mask_raw_pairwise(df, main_col, main_dir, aux_col, aux_dir)
    return pareto_mask_raw_scan(df, main_col, main_dir, aux_col, aux_dir)


def pareto_layers_raw(df: pd.DataFrame, config: Dict[str, Any], *, main_col: str | None = None, main_dir: str | None = None, aux_col: str | None = None, aux_dir: str | None = None) -> np.ndarray:
    data = df.reset_index(drop=True).copy()
    n = len(data)
    layers = np.zeros(n, dtype=int)
    active = np.ones(n, dtype=bool)
    layer = 1
    while active.any():
        idx = np.where(active)[0]
        cur = data.loc[idx].reset_index(drop=True)
        pf = pareto_mask_raw(cur, config, main_col=main_col, main_dir=main_dir, aux_col=aux_col, aux_dir=aux_dir)
        members = idx[pf]
        if len(members) == 0:
            layers[idx] = layer
            break
        layers[members] = layer
        active[members] = False
        layer += 1
        if layer > n + 1:
            raise RuntimeError("Pareto layering failed to converge.")
    return layers


def largest_contiguous_segment(values: np.ndarray, step: float) -> Tuple[float, float, int]:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return np.nan, np.nan, 0
    if values.size == 1:
        return float(values[0]), float(values[0]), 1
    best_a = cur_a = float(values[0])
    best_b = cur_b = float(values[0])
    best_len = cur_len = 1
    for prev, cur in zip(values[:-1], values[1:]):
        if abs(float(cur) - float(prev) - step) <= step * 1.5:
            cur_b = float(cur)
            cur_len += 1
        else:
            if cur_len > best_len:
                best_a, best_b, best_len = cur_a, cur_b, cur_len
            cur_a = cur_b = float(cur)
            cur_len = 1
    if cur_len > best_len:
        best_a, best_b, best_len = cur_a, cur_b, cur_len
    return best_a, best_b, best_len


def label_from_weight(w: float, config: Dict[str, Any], w_low: float | None = None, w_high: float | None = None) -> str:
    w_low = config.get("w_low", 0.33) if w_low is None else w_low
    w_high = config.get("w_high", 0.67) if w_high is None else w_high
    labels = config["preference_labels"]
    if w <= w_low:
        return labels["low"]
    if w >= w_high:
        return labels["high"]
    return labels["middle"]


def default_class_weight(label: str, config: Dict[str, Any]) -> float:
    labels = config["preference_labels"]
    if label == labels["low"]:
        return 0.20
    if label == labels["high"]:
        return 0.80
    return 0.50


def rank_scores(feasible: pd.DataFrame, score: np.ndarray, main_col: str, aux_col: str, aux_direction: str) -> Tuple[np.ndarray, np.ndarray]:
    # Always rank by score desc first, then main objective desc utility, then auxiliary utility desc.
    main_tie = feasible["z_main"].to_numpy(dtype=float)
    aux_tie = feasible["z_aux"].to_numpy(dtype=float)
    order = np.lexsort((-aux_tie, -main_tie, -np.asarray(score, dtype=float)))
    ranks = np.empty(len(feasible), dtype=int)
    ranks[order] = np.arange(1, len(feasible) + 1)
    return ranks, order


def build_analysis(df: pd.DataFrame, config: Dict[str, Any]) -> Dict[str, Any]:
    df = coerce_numeric_columns(df, config)
    if df.empty:
        raise ValueError("No valid numeric rows remain after cleaning required columns.")

    main_col = config["main_objective"]["column"]
    main_dir = config["main_objective"].get("direction", "max")
    aux_col = config["aux_objective"]["column"]
    aux_dir = config["aux_objective"].get("direction", "min")
    constraints = config.get("constraints", [])

    data = df.copy().reset_index(drop=True)
    data["uid"] = np.arange(len(data), dtype=int)
    if config.get("name_col") and config.get("name_col") in data.columns:
        data["__name__"] = data[config["name_col"]].astype(str)
    else:
        data["__name__"] = [f"M{i+1:04d}" for i in range(len(data))]
    if config.get("smiles_col") and config.get("smiles_col") in data.columns:
        data["__smiles__"] = data[config["smiles_col"]].astype(str)
    else:
        data["__smiles__"] = data["uid"].astype(str)

    # Pareto benchmark uses raw objective values + explicit directions only.
    # This matches the manuscript scripts and avoids robust-normalization-induced
    # changes in Pareto-front size.
    data["u_main_global"] = norm01(data[main_col], direction=main_dir)
    data["u_aux_global"] = norm01(data[aux_col], direction=aux_dir)
    data["UPF"] = pareto_mask_raw(data, config)

    data["feasible"] = apply_constraints(data, constraints)
    feasible = data.loc[data["feasible"]].copy().reset_index(drop=True)
    if feasible.empty:
        raise ValueError("No samples satisfy the configured hard constraints.")

    feasible["z_main"] = robust_norm(feasible[main_col], direction=main_dir)
    feasible["z_aux"] = robust_norm(feasible[aux_col], direction=aux_dir)
    feasible["u_main"] = norm01(feasible[main_col], direction=main_dir)
    feasible["u_aux"] = norm01(feasible[aux_col], direction=aux_dir)
    for con in constraints:
        feasible[f"u_{con['column']}"] = norm01(feasible[con["column"]], direction=con.get("direction", "max"))

    # CPF and Pareto layers use the same raw-value Pareto definition as the
    # original case scripts. CAPR scores below still use z_main/z_aux.
    feasible["CPF"] = pareto_mask_raw(feasible, config)
    top_k = max(1, int(feasible["CPF"].sum()))
    feasible["pareto_layer"] = pareto_layers_raw(feasible, config)

    n_scan = int(config.get("n_scan", 501))
    if n_scan < 11:
        n_scan = 11
    weights = np.linspace(0, 1, n_scan)
    step = float(weights[1] - weights[0]) if len(weights) > 1 else 1.0
    score_matrix = weights.reshape(1, -1) * feasible["z_main"].to_numpy().reshape(-1, 1) + (1 - weights.reshape(1, -1)) * feasible["z_aux"].to_numpy().reshape(-1, 1)
    rank_matrix = np.zeros_like(score_matrix, dtype=int)
    for j in range(n_scan):
        ranks, _ = rank_scores(feasible, score_matrix[:, j], main_col, aux_col, aux_dir)
        rank_matrix[:, j] = ranks
    top_mask = rank_matrix <= top_k

    starts, ends, lens, rep_weights, best_weights, best_ranks = [], [], [], [], [], []
    for i in range(len(feasible)):
        active_w = weights[top_mask[i]]
        if active_w.size == 0:
            bw = float(weights[int(np.argmin(rank_matrix[i]))])
            a, b, seg_len, rep_w = np.nan, np.nan, 0, bw
        else:
            a, b, seg_len = largest_contiguous_segment(active_w, step)
            rep_w = float((a + b) / 2)
            bw = float(weights[int(np.argmin(rank_matrix[i]))])
        starts.append(a); ends.append(b); lens.append(seg_len)
        rep_weights.append(rep_w); best_weights.append(bw); best_ranks.append(int(rank_matrix[i].min()))

    feasible["dominant_interval_start"] = starts
    feasible["dominant_interval_end"] = ends
    feasible["dominant_interval_len"] = lens
    feasible["dominant_interval_width"] = feasible["dominant_interval_end"] - feasible["dominant_interval_start"]
    feasible["representative_weight"] = rep_weights
    feasible["best_weight"] = best_weights
    feasible["best_rank"] = best_ranks
    feasible["capr_label"] = feasible["representative_weight"].apply(lambda w: label_from_weight(float(w), config))

    class_rep = {}
    for lab in config["preference_labels"].values():
        sub = feasible.loc[feasible["capr_label"] == lab, "representative_weight"].dropna()
        class_rep[lab] = float(np.nanmedian(sub)) if len(sub) else default_class_weight(lab, config)
    feasible["class_rep_weight"] = feasible["capr_label"].map(class_rep)
    feasible["capr_score"] = feasible["class_rep_weight"] * feasible["z_main"] + (1 - feasible["class_rep_weight"]) * feasible["z_aux"]
    feasible["u_capr_score"] = norm01(feasible["capr_score"], direction="max")

    ranked_parts = []
    labels = config["preference_labels"]
    for lab in [labels["low"], labels["middle"], labels["high"]]:
        sub = feasible.loc[feasible["capr_label"] == lab].copy()
        if sub.empty:
            continue
        if lab == labels["low"]:
            sub = sub.sort_values(["capr_score", "z_aux", "z_main"], ascending=[False, False, False])
        elif lab == labels["high"]:
            sub = sub.sort_values(["capr_score", "z_main", "z_aux"], ascending=[False, False, False])
        else:
            sub["balance_min_norm"] = sub[["z_main", "z_aux"]].min(axis=1)
            sub = sub.sort_values(["capr_score", "balance_min_norm", "z_main", "z_aux"], ascending=[False, False, False, False])
        sub["class_rank"] = np.arange(1, len(sub) + 1)
        ranked_parts.append(sub)
    ranked = pd.concat(ranked_parts, ignore_index=True) if ranked_parts else feasible.copy()
    capr_top = feasible.sort_values(["capr_score", "z_main", "z_aux"], ascending=[False, False, False]).head(top_k).copy()
    capr_set = set(capr_top["uid"].astype(int))
    feasible["CAPR_topk"] = feasible["uid"].isin(capr_set)
    capr_top = feasible.loc[feasible["CAPR_topk"]].copy()

    cpf_set = set(feasible.loc[feasible["CPF"], "uid"].astype(int))
    upf_set = set(data.loc[data["UPF"], "uid"].astype(int))

    # Synchronize benchmark memberships back to the full dataset table.
    data["CPF"] = data["uid"].isin(cpf_set)
    data["CAPR_topk"] = data["uid"].isin(capr_set)
    data["pareto_layer"] = np.nan
    layer_map = feasible.set_index("uid")["pareto_layer"].to_dict()
    data.loc[data["uid"].isin(layer_map.keys()), "pareto_layer"] = data.loc[data["uid"].isin(layer_map.keys()), "uid"].map(layer_map)
    data["pareto_layer"] = pd.to_numeric(data["pareto_layer"], errors="coerce")
    data["UPF_feasible"] = data["UPF"] & data["feasible"]

    scan_records = []
    for j, w in enumerate(weights):
        idx = np.where(rank_matrix[:, j] <= top_k)[0]
        top_sub = feasible.iloc[idx]
        top_set = set(top_sub["uid"].astype(int))
        union = top_set | cpf_set
        rec = {
            "w": float(w),
            "cpf_overlap_ratio": len(top_set & cpf_set) / max(1, top_k),
            "cpf_jaccard": len(top_set & cpf_set) / max(1, len(union)),
            "mean_main": float(top_sub[main_col].mean()),
            "mean_aux": float(top_sub[aux_col].mean()),
        }
        for lab in config["preference_labels"].values():
            rec[f"n_{lab}"] = int((top_sub["capr_label"] == lab).sum())
        scan_records.append(rec)
    scan_df = pd.DataFrame(scan_records)

    sensitivity_df = compute_boundary_sensitivity(feasible, config, capr_set, top_k)
    summary = build_summary(data, feasible, capr_top, config, cpf_set, capr_set, upf_set, class_rep, sensitivity_df, top_k)

    # Pairwise set-relationship table for Pareto benchmark comparison.
    benchmark_rows = []
    method_sets = {
        "UPF": upf_set,
        "CPF": cpf_set,
        "CAPR_topk": capr_set,
    }
    for a_name, a_set in method_sets.items():
        for b_name, b_set in method_sets.items():
            union = a_set | b_set
            benchmark_rows.append({
                "method_a": a_name,
                "method_b": b_name,
                "size_a": len(a_set),
                "size_b": len(b_set),
                "overlap": len(a_set & b_set),
                "jaccard": len(a_set & b_set) / max(1, len(union)),
            })
    benchmark_df = pd.DataFrame(benchmark_rows)

    layer_stats = feasible.groupby("pareto_layer", as_index=False).agg(
        n=("uid", "size"),
        median_main=(main_col, "median"),
        median_aux=(aux_col, "median"),
        median_capr=("u_capr_score", "median"),
        cpf_fraction=("CPF", "mean"),
        capr_fraction=("CAPR_topk", "mean"),
    )

    return {
        "data": data,
        "feasible": feasible,
        "ranked": ranked,
        "capr_top": capr_top,
        "scan": scan_df,
        "sensitivity": sensitivity_df,
        "weights": weights,
        "rank_matrix": rank_matrix,
        "top_mask": top_mask,
        "top_k": top_k,
        "class_rep_weights": class_rep,
        "benchmark": benchmark_df,
        "layer_stats": layer_stats,
        "summary": summary,
    }


def compute_boundary_sensitivity(feasible: pd.DataFrame, config: Dict[str, Any], default_capr_set: set[int], top_k: int) -> pd.DataFrame:
    base_labels = feasible["capr_label"].astype(str).to_numpy()
    base_scores = feasible["capr_score"].to_numpy(dtype=float)
    base_ranks, _ = rank_scores(feasible, base_scores, config["main_objective"]["column"], config["aux_objective"]["column"], config["aux_objective"].get("direction", "min"))
    rows = []
    grid = np.round(np.linspace(0.25, 0.45, 41), 3)
    label_values = list(config["preference_labels"].values())
    for wl in grid:
        wh = float(1 - wl)
        tmp = feasible.copy()
        tmp["tmp_label"] = tmp["representative_weight"].apply(lambda w: label_from_weight(float(w), config, float(wl), wh))
        tmp_class_rep = {}
        for lab in label_values:
            sub = tmp.loc[tmp["tmp_label"] == lab, "representative_weight"].dropna()
            tmp_class_rep[lab] = float(np.nanmedian(sub)) if len(sub) else default_class_weight(lab, config)
        tmp["tmp_class_weight"] = tmp["tmp_label"].map(tmp_class_rep)
        tmp["tmp_score"] = tmp["tmp_class_weight"] * tmp["z_main"] + (1 - tmp["tmp_class_weight"]) * tmp["z_aux"]
        tmp_rank, _ = rank_scores(tmp, tmp["tmp_score"].to_numpy(), config["main_objective"]["column"], config["aux_objective"]["column"], config["aux_objective"].get("direction", "min"))
        tmp["tmp_rank"] = tmp_rank
        top = tmp.sort_values(["tmp_score", "z_main", "z_aux"], ascending=[False, False, False]).head(top_k)
        top_set = set(top["uid"].astype(int))
        union = top_set | default_capr_set
        rho = np.nan
        if len(tmp_rank) >= 3 and np.nanstd(base_ranks) > 0 and np.nanstd(tmp_rank) > 0:
            rho, _ = spearmanr(base_ranks, tmp_rank)
        rows.append({
            "W_LOW": float(wl),
            "W_HIGH": wh,
            "topk_overlap_ratio": len(top_set & default_capr_set) / max(1, top_k),
            "topk_jaccard_vs_default": len(top_set & default_capr_set) / max(1, len(union)),
            "class_consistency": float(np.mean(tmp["tmp_label"].astype(str).to_numpy() == base_labels)),
            "rank_spearman": float(rho) if np.isfinite(rho) else np.nan,
        })
    return pd.DataFrame(rows)


def build_summary(data: pd.DataFrame, feasible: pd.DataFrame, capr_top: pd.DataFrame, config: Dict[str, Any], cpf_set: set[int], capr_set: set[int], upf_set: set[int], class_rep: Dict[str, float], sens: pd.DataFrame, top_k: int) -> Dict[str, Any]:
    union = cpf_set | capr_set
    overlap = cpf_set & capr_set
    rows_by_label = feasible["capr_label"].value_counts().to_dict()
    upf_feasible = upf_set & set(data.loc[data["feasible"], "uid"].astype(int))
    upf_cpf_union = upf_set | cpf_set
    upf_capr_union = upf_set | capr_set
    return {
        "case_id": config.get("id", "custom"),
        "title": config.get("title", "Custom CAPR analysis"),
        "n_total": int(len(data)),
        "n_feasible": int(len(feasible)),
        "feasible_ratio": float(len(feasible) / max(1, len(data))),
        "upf_size": int(len(upf_set)),
        "upf_feasible": int(len(upf_feasible)),
        "upf_feasible_ratio": float(len(upf_feasible) / max(1, len(upf_set))),
        "cpf_size": int(len(cpf_set)),
        "capr_topk": int(len(capr_set)),
        "top_k": int(top_k),
        "cpf_only": int(len(cpf_set - capr_set)),
        "overlap": int(len(overlap)),
        "capr_only": int(len(capr_set - cpf_set)),
        "jaccard": float(len(overlap) / max(1, len(union))),
        "upf_cpf_overlap": int(len(upf_set & cpf_set)),
        "upf_cpf_jaccard": float(len(upf_set & cpf_set) / max(1, len(upf_cpf_union))),
        "upf_capr_overlap": int(len(upf_set & capr_set)),
        "upf_capr_jaccard": float(len(upf_set & capr_set) / max(1, len(upf_capr_union))),
        "n_layers": int(feasible["pareto_layer"].max()) if len(feasible) else 0,
        "class_counts": {str(k): int(v) for k, v in rows_by_label.items()},
        "class_rep_weights": {str(k): round(float(v), 4) for k, v in class_rep.items()},
        "mean_sensitivity_overlap": float(sens["topk_overlap_ratio"].mean()) if len(sens) else np.nan,
        "mean_rank_stability": float(sens["rank_spearman"].mean()) if len(sens) else np.nan,
        "mean_class_consistency": float(sens["class_consistency"].mean()) if len(sens) else np.nan,
    }


def export_tables(result: Dict[str, Any], out_dir: Path) -> List[str]:
    ensure_dir(out_dir)
    files = []
    table_map = {
        "all_data_with_feasibility.csv": result["data"],
        "feasible_CAPR_CPF_results.csv": result["feasible"],
        "CAPR_ranked_by_preference.csv": result["ranked"],
        "CAPR_topk.csv": result["capr_top"],
        "CAPR_weight_scan.csv": result["scan"],
        "CAPR_boundary_sensitivity.csv": result["sensitivity"],
        "Pareto_benchmark_overlap.csv": result["benchmark"],
        "Pareto_layer_statistics.csv": result["layer_stats"],
    }
    for name, df in table_map.items():
        path = out_dir / name
        df.to_csv(path, index=False, encoding="utf-8-sig")
        files.append(name)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(result["summary"], f, ensure_ascii=False, indent=2)
    files.append("summary.json")
    return files


def make_zip(out_dir: Path, zip_name: str = "CAPR_results", progress_cb=None) -> Path:
    """Create a fast downloadable archive for one run.

    Important implementation details:
    1) The ZIP is written through a temporary file and all existing ZIP/TMP files
       are excluded, so the archive never tries to include itself.
    2) Already-compressed publication assets such as PNG/PDF/TIFF are stored
       without recompression. CSV/JSON/SVG are compressed lightly. This makes
       the final packaging step much faster while preserving all outputs.
    3) A progress callback can update the web progress bar during long archives.
    """
    import zipfile

    out_dir = Path(out_dir)
    zip_path = out_dir / f"{zip_name}.zip"
    tmp_path = out_dir / f".{zip_name}.zip.tmp"

    for p in (zip_path, tmp_path):
        if p.exists():
            p.unlink()

    skip_suffixes = {".zip", ".tmp"}
    store_suffixes = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".pdf"}

    files = [
        p for p in sorted(out_dir.rglob("*"))
        if p.is_file()
        and p.name not in {zip_path.name, tmp_path.name}
        and p.suffix.lower() not in skip_suffixes
    ]

    n_files = max(1, len(files))
    if progress_cb:
        progress_cb(88, f"Packaging {len(files)} files into a ZIP archive")

    with zipfile.ZipFile(tmp_path, mode="w") as zf:
        for i, p in enumerate(files, start=1):
            arcname = str(p.relative_to(out_dir)).replace("\\", "/")
            suffix = p.suffix.lower()
            if suffix in store_suffixes:
                zf.write(p, arcname=arcname, compress_type=zipfile.ZIP_STORED)
            else:
                try:
                    zf.write(p, arcname=arcname, compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)
                except TypeError:
                    zf.write(p, arcname=arcname, compress_type=zipfile.ZIP_DEFLATED)

            if progress_cb and (i == 1 or i == n_files or i % 3 == 0):
                pct = 88 + int(10 * i / n_files)
                progress_cb(min(98, pct), f"Packaging outputs: {i}/{n_files} files archived")

    tmp_path.replace(zip_path)
    if progress_cb:
        progress_cb(99, "ZIP archive is ready")
    return zip_path
