# -*- coding: utf-8 -*-
"""CAPR preference-ranking core aligned with the latest manuscript logic.

CAPR is implemented here as a constraint-aware preference ranking layer, not as
a full Pareto-front recovery algorithm.

Workflow
--------
1. Apply hard constraints first to define the feasible domain.
2. Normalize the soft objectives in a direction-consistent manner inside the
   feasible domain: Dv -> higher is better; Tdec -> higher is better.
3. Dense weight scan over w in [0, 1]:
      S_i(w) = w * z_Dv,i + (1 - w) * z_Tdec,i
   where w is the Dv preference weight.
4. Track top-k composition changes across the scan and form stable intervals.
5. Select a representative weight according to the requested preference mode:
   Tdec_preferred, Balanced, or Dv_preferred.
6. Rank candidates with the representative-weight score and class-specific
   tie-breaking rules.

SAScore is treated as a hard synthetic-accessibility constraint by default, not
as a soft optimization target.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import hashlib

import numpy as np
import pandas as pd

PreferenceMode = Literal["Dv_preferred", "Balanced", "Tdec_preferred"]
ConstraintType = Literal[">=", "<=", "lower", "upper"]


@dataclass
class ConstraintSpec:
    col_name: str
    threshold: float
    ctype: ConstraintType = ">="


@dataclass
class CAPRScanConfig:
    preference_mode: PreferenceMode = "Balanced"
    n_scan_points: int = 501
    w_low: float = 0.33
    w_high: float = 0.67
    top_k: Optional[int] = None
    representative_strategy: str = "longest_interval"


def _as_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _normalize_max(series: pd.Series, reference_mask: Optional[np.ndarray] = None) -> pd.Series:
    """Min-max normalize a higher-is-better property to [0, 1]."""
    x = _as_numeric(series).astype(float)
    if reference_mask is not None and reference_mask.any():
        ref = x[reference_mask]
    else:
        ref = x
    ref = ref.dropna()
    if ref.empty:
        return pd.Series(np.zeros(len(x)), index=series.index, dtype=float)
    lo = float(ref.min())
    hi = float(ref.max())
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return pd.Series(np.ones(len(x)) * 0.5, index=series.index, dtype=float)
    return ((x - lo) / (hi - lo)).clip(0.0, 1.0).fillna(0.0)


def build_constraints(
    sascore_max: Optional[float] = 7.0,
    dv_min: Optional[float] = 8500.0,
    tdec_min: Optional[float] = 200.0,
    dv_max: Optional[float] = None,
    tdec_max: Optional[float] = None,
) -> List[ConstraintSpec]:
    constraints: List[ConstraintSpec] = []
    if sascore_max is not None:
        constraints.append(ConstraintSpec("SAScore", float(sascore_max), "<="))
    if dv_min is not None:
        constraints.append(ConstraintSpec("Dv", float(dv_min), ">="))
    if tdec_min is not None:
        constraints.append(ConstraintSpec("Tdec", float(tdec_min), ">="))
    if dv_max is not None:
        constraints.append(ConstraintSpec("Dv", float(dv_max), "<="))
    if tdec_max is not None:
        constraints.append(ConstraintSpec("Tdec", float(tdec_max), "<="))
    return constraints


def feasible_mask(df: pd.DataFrame, constraints: Sequence[ConstraintSpec]) -> Tuple[np.ndarray, pd.DataFrame]:
    """Return feasible mask plus per-constraint violation columns."""
    if len(df) == 0:
        return np.array([], dtype=bool), pd.DataFrame(index=df.index)
    mask = np.ones(len(df), dtype=bool)
    vdf = pd.DataFrame(index=df.index)
    for spec in constraints:
        if spec.col_name not in df.columns:
            # Missing constraints are treated as violated to avoid false positives.
            mask &= False
            vdf[f"v_{spec.col_name}"] = np.ones(len(df), dtype=float)
            continue
        x = _as_numeric(df[spec.col_name]).to_numpy(dtype=float)
        tau = float(spec.threshold)
        denom = abs(tau) if abs(tau) > 1e-12 else 1.0
        if spec.ctype in (">=", "lower"):
            ok = x >= tau
            v = np.maximum(0.0, (tau - x) / denom)
        elif spec.ctype in ("<=", "upper"):
            ok = x <= tau
            v = np.maximum(0.0, (x - tau) / denom)
        else:
            raise ValueError(f"Unsupported constraint type: {spec.ctype}")
        ok = ok & np.isfinite(x)
        mask &= ok
        vdf[f"v_{spec.col_name}"] = np.where(np.isfinite(v), v, 1.0)
    return mask, vdf


def pareto_front_mask(
    df: pd.DataFrame,
    cols: Sequence[str] = ("Dv", "Tdec"),
    directions: Sequence[str] = ("max", "max"),
) -> np.ndarray:
    """Return first-layer Pareto front mask for a small/medium DataFrame."""
    if len(cols) != len(directions):
        raise ValueError("cols and directions must have the same length.")
    if len(df) == 0:
        return np.array([], dtype=bool)
    X = []
    for c, d in zip(cols, directions):
        x = _as_numeric(df[c]).fillna(-np.inf).to_numpy(dtype=float)
        if d == "min":
            x = -x
        X.append(x)
    A = np.vstack(X).T
    n = A.shape[0]
    front = np.ones(n, dtype=bool)
    for i in range(n):
        if not front[i]:
            continue
        # j dominates i if all objectives >= and at least one >
        dominated = np.all(A >= A[i], axis=1) & np.any(A > A[i], axis=1)
        dominated[i] = False
        if dominated.any():
            front[i] = False
    return front


def _class_of_weight(w: float, w_low: float, w_high: float) -> PreferenceMode:
    if w <= w_low:
        return "Tdec_preferred"
    if w >= w_high:
        return "Dv_preferred"
    return "Balanced"


def _hash_topk(indices: Sequence[int]) -> str:
    text = ",".join(map(str, sorted(indices)))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def _scan_topk(df: pd.DataFrame, w_grid: np.ndarray, top_k: int) -> Tuple[pd.DataFrame, Dict[float, np.ndarray]]:
    rows = []
    topk_by_w: Dict[float, np.ndarray] = {}
    z_dv = df["z_Dv"].to_numpy(dtype=float)
    z_td = df["z_Tdec"].to_numpy(dtype=float)
    index_values = df.index.to_numpy()
    for w in w_grid:
        score = w * z_dv + (1.0 - w) * z_td
        order_pos = np.argsort(-score, kind="mergesort")
        k_pos = order_pos[:top_k]
        top_indices = index_values[k_pos]
        topk_by_w[float(w)] = top_indices
        top1_idx = top_indices[0] if len(top_indices) else None
        top1_smiles = df.loc[top1_idx, "SMILES"] if top1_idx is not None and "SMILES" in df.columns else ""
        rows.append({
            "w_Dv": float(w),
            "w_Tdec": float(1.0 - w),
            "top_k": int(top_k),
            "top1_index": int(top1_idx) if top1_idx is not None else -1,
            "top1_SMILES": top1_smiles,
            "top1_score": float(score[k_pos[0]]) if len(k_pos) else np.nan,
            "topk_hash": _hash_topk(top_indices),
            "topk_indices": ";".join(map(str, top_indices)),
        })
    return pd.DataFrame(rows), topk_by_w


def _stable_intervals(scan_df: pd.DataFrame, w_low: float, w_high: float) -> pd.DataFrame:
    if scan_df.empty:
        return pd.DataFrame(columns=["interval_id", "w_start", "w_end", "w_mid", "n_points", "topk_hash", "preference_class"])
    rows = []
    start_i = 0
    hashes = scan_df["topk_hash"].tolist()
    for i in range(1, len(scan_df) + 1):
        is_end = i == len(scan_df) or hashes[i] != hashes[start_i]
        if not is_end:
            continue
        block = scan_df.iloc[start_i:i]
        w_start = float(block["w_Dv"].iloc[0])
        w_end = float(block["w_Dv"].iloc[-1])
        w_mid = 0.5 * (w_start + w_end)
        rows.append({
            "interval_id": len(rows) + 1,
            "w_start": w_start,
            "w_end": w_end,
            "w_mid": w_mid,
            "width": float(w_end - w_start),
            "n_points": int(len(block)),
            "top_k": int(block["top_k"].iloc[0]),
            "topk_hash": str(block["topk_hash"].iloc[0]),
            "topk_indices": str(block["topk_indices"].iloc[0]),
            "preference_class": _class_of_weight(w_mid, w_low, w_high),
        })
        start_i = i
    return pd.DataFrame(rows)


def _target_center(mode: PreferenceMode) -> float:
    if mode == "Dv_preferred":
        return 1.0
    if mode == "Tdec_preferred":
        return 0.0
    return 0.5


def _choose_interval(intervals: pd.DataFrame, mode: PreferenceMode) -> pd.Series:
    if intervals.empty:
        raise RuntimeError("Cannot choose representative weight because no stable intervals are available.")
    sub = intervals[intervals["preference_class"] == mode].copy()
    if sub.empty:
        # Fallback to the interval nearest the desired center.
        sub = intervals.copy()
    center = _target_center(mode)
    sub["center_distance"] = (sub["w_mid"] - center).abs()
    # Longest stable interval first; if tied, nearest to class center.
    sub = sub.sort_values(["width", "n_points", "center_distance"], ascending=[False, False, True])
    return sub.iloc[0]


def capr_preference_scan(
    df: pd.DataFrame,
    preference_mode: PreferenceMode = "Balanced",
    sascore_max: Optional[float] = 7.0,
    dv_min: Optional[float] = 8500.0,
    tdec_min: Optional[float] = 200.0,
    dv_max: Optional[float] = None,
    tdec_max: Optional[float] = None,
    n_scan_points: int = 501,
    w_low: float = 0.33,
    w_high: float = 0.67,
    top_k: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Run manuscript-style CAPR scanning and return ranked candidates.

    Parameters
    ----------
    df
        Candidate properties containing SMILES, Dv, Tdec and SAScore.
    preference_mode
        Dv_preferred, Balanced or Tdec_preferred. w is the Dv weight.
    top_k
        Number of top candidates tracked during weight scanning. For agent use,
        this is usually required_n; for paper case studies it may be set to the
        size of the constrained Pareto front.
    """
    if preference_mode not in {"Dv_preferred", "Balanced", "Tdec_preferred"}:
        raise ValueError(f"Unsupported preference_mode: {preference_mode}")
    if not (0.0 <= w_low < w_high <= 1.0):
        raise ValueError("Require 0 <= w_low < w_high <= 1.")
    n_scan_points = max(3, int(n_scan_points))

    out = df.copy().reset_index(drop=True)
    constraints = build_constraints(
        sascore_max=sascore_max,
        dv_min=dv_min,
        tdec_min=tdec_min,
        dv_max=dv_max,
        tdec_max=tdec_max,
    )
    mask, vdf = feasible_mask(out, constraints)
    for c in vdf.columns:
        out[c] = vdf[c].to_numpy(dtype=float)
    out["is_feasible"] = mask
    out["is_safe"] = mask  # backward-compatible UI alias

    # Normalize objectives using the feasible domain when available.
    ref_mask = mask if mask.any() else None
    out["z_Dv"] = _normalize_max(out["Dv"], ref_mask)
    out["z_Tdec"] = _normalize_max(out["Tdec"], ref_mask)
    out["balance_min_norm"] = np.minimum(out["z_Dv"].to_numpy(float), out["z_Tdec"].to_numpy(float))

    feasible = out[out["is_feasible"]].copy()
    if feasible.empty:
        # No feasible candidates: return an infeasible diagnostic ranking.
        out["CAPR"] = -vdf.sum(axis=1).to_numpy(dtype=float) if not vdf.empty else 0.0
        out["CAPR_score"] = out["CAPR"]
        out["preference_mode"] = preference_mode
        out["representative_weight"] = np.nan
        out["representative_weight_Tdec"] = np.nan
        out["top_k_rank"] = np.arange(1, len(out) + 1)
        out = out.sort_values("CAPR", ascending=False).reset_index(drop=True)
        meta = {
            "preference_mode": preference_mode,
            "representative_weight": None,
            "representative_weight_Tdec": None,
            "n_total": int(len(out)),
            "n_feasible": 0,
            "top_k": 0,
            "constraints": [asdict(c) for c in constraints],
            "warning": "No feasible candidates under the current constraints.",
        }
        return out, pd.DataFrame(), pd.DataFrame(), meta

    k = int(top_k) if top_k is not None else min(50, len(feasible))
    k = max(1, min(k, len(feasible)))

    w_grid = np.linspace(0.0, 1.0, n_scan_points)
    scan_df, _ = _scan_topk(feasible, w_grid, k)
    intervals = _stable_intervals(scan_df, w_low=w_low, w_high=w_high)
    chosen = _choose_interval(intervals, preference_mode)
    rep_w = float(chosen["w_mid"])

    out["CAPR_score"] = rep_w * out["z_Dv"] + (1.0 - rep_w) * out["z_Tdec"]
    # Infeasible candidates are excluded by sorting behind feasible candidates.
    out["CAPR"] = np.where(out["is_feasible"], out["CAPR_score"], -1.0 - vdf.sum(axis=1).to_numpy(dtype=float))
    out["preference_mode"] = preference_mode
    out["representative_weight"] = rep_w
    out["representative_weight_Dv"] = rep_w
    out["representative_weight_Tdec"] = 1.0 - rep_w
    out["representative_interval"] = f"[{float(chosen['w_start']):.4f}, {float(chosen['w_end']):.4f}]"
    out["stable_interval_id"] = int(chosen["interval_id"])

    if preference_mode == "Dv_preferred":
        sort_cols = ["is_feasible", "CAPR", "Dv", "Tdec", "SAScore"]
        asc = [False, False, False, False, True]
    elif preference_mode == "Tdec_preferred":
        sort_cols = ["is_feasible", "CAPR", "Tdec", "Dv", "SAScore"]
        asc = [False, False, False, False, True]
    else:
        sort_cols = ["is_feasible", "CAPR", "balance_min_norm", "Dv", "Tdec", "SAScore"]
        asc = [False, False, False, False, False, True]

    out = out.sort_values(sort_cols, ascending=asc, kind="mergesort").reset_index(drop=True)
    out["top_k_rank"] = np.arange(1, len(out) + 1)

    feasible_sorted = out[out["is_feasible"]].copy()
    try:
        cpf_mask = pareto_front_mask(feasible_sorted, cols=("Dv", "Tdec"), directions=("max", "max"))
        feasible_sorted["is_constrained_pareto"] = cpf_mask
        cpf_smiles = set(feasible_sorted.loc[cpf_mask, "SMILES"].astype(str))
        out["is_constrained_pareto"] = out["SMILES"].astype(str).isin(cpf_smiles)
    except Exception:
        out["is_constrained_pareto"] = False
        cpf_smiles = set()

    meta = {
        "preference_mode": preference_mode,
        "representative_weight": rep_w,
        "representative_weight_Dv": rep_w,
        "representative_weight_Tdec": 1.0 - rep_w,
        "representative_interval": out["representative_interval"].iloc[0],
        "stable_interval_id": int(chosen["interval_id"]),
        "n_total": int(len(out)),
        "n_feasible": int(mask.sum()),
        "top_k": int(k),
        "n_scan_points": int(n_scan_points),
        "w_low": float(w_low),
        "w_high": float(w_high),
        "constraints": [asdict(c) for c in constraints],
        "n_stable_intervals": int(len(intervals)),
        "n_constrained_pareto": int(len(cpf_smiles)),
    }
    return out, scan_df, intervals, meta


def capr_sensitivity_analysis(
    df: pd.DataFrame,
    preference_mode: PreferenceMode = "Balanced",
    sascore_max: Optional[float] = 7.0,
    dv_min: Optional[float] = 8500.0,
    tdec_min: Optional[float] = 200.0,
    dv_max: Optional[float] = None,
    tdec_max: Optional[float] = None,
    n_scan_points: int = 501,
    top_k: Optional[int] = None,
    w_low_values: Optional[Iterable[float]] = None,
) -> pd.DataFrame:
    """Sensitivity analysis for preference-boundary choices.

    Varies w_low while setting w_high = 1 - w_low, then compares each top-k set
    with the reference boundary pair w_low=0.33, w_high=0.67.
    """
    if w_low_values is None:
        w_low_values = np.linspace(0.25, 0.45, 9)

    ref_ranked, _, _, ref_meta = capr_preference_scan(
        df,
        preference_mode=preference_mode,
        sascore_max=sascore_max,
        dv_min=dv_min,
        tdec_min=tdec_min,
        dv_max=dv_max,
        tdec_max=tdec_max,
        n_scan_points=n_scan_points,
        w_low=0.33,
        w_high=0.67,
        top_k=top_k,
    )
    k = int(ref_meta.get("top_k") or top_k or min(50, len(ref_ranked)))
    ref_set = set(ref_ranked.loc[ref_ranked["is_feasible"], "SMILES"].head(k).astype(str))

    rows = []
    for wl in w_low_values:
        wl = float(wl)
        wh = 1.0 - wl
        if not (0.0 <= wl < wh <= 1.0):
            continue
        ranked, _, _, meta = capr_preference_scan(
            df,
            preference_mode=preference_mode,
            sascore_max=sascore_max,
            dv_min=dv_min,
            tdec_min=tdec_min,
            dv_max=dv_max,
            tdec_max=tdec_max,
            n_scan_points=n_scan_points,
            w_low=wl,
            w_high=wh,
            top_k=top_k,
        )
        cur_set = set(ranked.loc[ranked["is_feasible"], "SMILES"].head(k).astype(str))
        union = ref_set | cur_set
        inter = ref_set & cur_set
        rows.append({
            "w_low": wl,
            "w_high": wh,
            "preference_mode": preference_mode,
            "representative_weight_Dv": meta.get("representative_weight_Dv"),
            "representative_weight_Tdec": meta.get("representative_weight_Tdec"),
            "n_feasible": meta.get("n_feasible"),
            "top_k": k,
            "topk_overlap": len(inter),
            "topk_jaccard_vs_reference": float(len(inter) / len(union)) if union else np.nan,
            "n_stable_intervals": meta.get("n_stable_intervals"),
        })
    return pd.DataFrame(rows)


# Backward-compatible wrapper name used by older code.
def capr_three_props(
    df: pd.DataFrame,
    tdec_min: float = 200.0,
    sascore_max: Optional[float] = 7.0,
    dv_min: Optional[float] = 8500.0,
    is_min: Optional[float] = None,
    w_dv: float = 0.5,
    w_is: float = 0.5,
    preference_mode: PreferenceMode = "Balanced",
    n_scan_points: int = 501,
    w_low: float = 0.33,
    w_high: float = 0.67,
    top_k: Optional[int] = None,
    **kwargs,
) -> pd.DataFrame:
    ranked, _, _, _ = capr_preference_scan(
        df,
        preference_mode=preference_mode,
        sascore_max=sascore_max,
        dv_min=dv_min,
        tdec_min=tdec_min,
        n_scan_points=n_scan_points,
        w_low=w_low,
        w_high=w_high,
        top_k=top_k,
    )
    return ranked
