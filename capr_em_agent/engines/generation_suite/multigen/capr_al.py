"""Three-preference, multi-round iterative CAPR active learning (Dv/Tdec only).

No hard Dv/Tdec constraints are applied by default. Every round:
  1. a generator produces candidate SMILES from the current track corpus,
  2. Dv / Tdec are predicted with the exported TabPFN RDKit2D bundles
     (posterior median plus Gaussian-equivalent q10-q90 spread),
  3. incumbent and novel candidate records are jointly normalized and
     CAPR-ranked under the track preference using spread-adjusted scores,
  4. up to `feedback_fraction` (default 50% -> 664 of 1,329) new candidates
     that outrank the incumbent replacement boundary replace the same number
     of lowest-ranked incumbents; no forced replacement occurs.

Optional hard constraints (Dv > dv_min, Tdec > tdec_min) remain available via
CLI flags. Ablation switches: use_capr=False (random feedback) and
update_corpus=False (never update the corpus).
"""
from __future__ import annotations

import random
import inspect
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from src.capr.capr_engine import capr_rank
from src.properties.predictor import predict_properties

from .pareto import hypervolume_2d

# Three preference directions requested by the user.
PREFERENCES = ["Dv", "Balanced", "Tdec"]

DEFAULT_DV_MIN = None
DEFAULT_TDEC_MIN = None
DEFAULT_FEEDBACK_FRACTION = 0.5
DEFAULT_ROUNDS = 6
LCB_K = 1.64          # fixed spread-penalty coefficient; not a calibrated 95% LCB


def constraints_active(dv_min, tdec_min) -> bool:
    return dv_min is not None or tdec_min is not None


def constraints_mask(df: pd.DataFrame, dv_min: Optional[float] = None,
                     tdec_min: Optional[float] = None) -> pd.Series:
    """Optional property-threshold feasibility; no AD gate is implemented."""
    d = pd.to_numeric(df.get("Dv_pred", pd.Series(index=df.index, dtype=float)), errors="coerce")
    t = pd.to_numeric(df.get("Tdec_pred", pd.Series(index=df.index, dtype=float)), errors="coerce")
    m = pd.Series(True, index=df.index)
    if dv_min is not None:
        m &= d > dv_min
    if tdec_min is not None:
        m &= t > tdec_min
    return m


def add_lcb_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Conservative ranking scores: pred - k*std (std NaN treated as 0)."""
    out = df.copy()
    for name in ("Dv", "Tdec"):
        pred = pd.to_numeric(out[f"{name}_pred"], errors="coerce")
        std = pd.to_numeric(out.get(f"{name}_std", pd.Series(0.0, index=out.index)),
                            errors="coerce").fillna(0.0)
        out[f"{name}_lcb"] = pred - LCB_K * std
    return out


def rank_with_preference(df: pd.DataFrame, preference: str,
                         n_scan: int = 501, w_low: float = 0.33, w_high: float = 0.67):
    """CAPR-rank all candidates under the preference; returns ranked df."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["canonical_smiles"])
    return capr_rank(
        df, main="Dv_lcb", aux="Tdec_lcb", main_dir="max", aux_dir="max",
        preference=preference, n_scan=n_scan, w_low=w_low, w_high=w_high,
        feedback_fraction=DEFAULT_FEEDBACK_FRACTION,
    )


def predict_candidates(smiles: list[str], models_dir: str | Path, strict: bool = True) -> pd.DataFrame:
    """Predict Dv/Tdec posterior summaries for valid, unique SMILES."""
    models_dir = Path(models_dir)
    unique = list(dict.fromkeys(s for s in smiles if s))
    if not unique:
        return pd.DataFrame(columns=["canonical_smiles", "Dv_pred", "Tdec_pred"])
    df = pd.DataFrame({"canonical_smiles": unique})
    pred = predict_properties(df, models_dir=str(models_dir))
    for c in ("Dv_pred", "Tdec_pred", "Dv_std", "Tdec_std"):
        if c in pred.columns:
            pred[c] = pd.to_numeric(pred[c], errors="coerce")
    return pred


def _select_pool(df_all, models_dir, dv_min, tdec_min, preference, n_scan, top_k=None):
    """Predict (if needed), then return the ranked df: all candidates by
    default, only hard-feasible ones when constraint thresholds are set."""
    if df_all is None or len(df_all) == 0:
        return pd.DataFrame(columns=["canonical_smiles"])
    pool = add_lcb_columns(df_all)
    if constraints_active(dv_min, tdec_min):
        pool = pool[constraints_mask(pool, dv_min, tdec_min)].copy()
    return capr_rank(pool, main="Dv_lcb", aux="Tdec_lcb", main_dir="max", aux_dir="max",
                     preference=preference, n_scan=n_scan, top_k=top_k,
                     feedback_fraction=DEFAULT_FEEDBACK_FRACTION)


def _bootstrap_members(initial, preference, models_dir, dv_min, tdec_min, n_scan):
    """Initialize corpus and derive optional preference context from its scan.

    Initial scores are NOT stored on members and are never compared with later
    round scores. Every replacement re-evaluates incumbents and candidates
    jointly on a single current-round normalization scale.
    """
    ranked = _select_pool(predict_candidates(initial, models_dir), models_dir,
                          dv_min, tdec_min, preference, n_scan)
    rep_weights = dict(ranked.attrs.get("class_rep_weights", {})) if len(ranked) else {}
    return [{"smiles":s,"entry":0} for s in initial], rep_weights


def _replace_members(members, feedback, combined_ranked, r):
    """Replace the k lowest-ranked incumbents using one common current-round scale.

    Incumbents and new candidates are ranked together, so no score calculated
    under a previous round's independently-normalized scale is ever compared.
    """
    k=min(int(len(feedback)),len(members))
    if k<=0: return members,0
    score_col="preference_score"
    score_map=dict(zip(combined_ranked["canonical_smiles"].astype(str),
                       pd.to_numeric(combined_ranked[score_col],errors="coerce")))
    ordered=sorted(members,key=lambda m:(float(score_map.get(m["smiles"],-np.inf)),m["entry"],m["smiles"]))
    keep=ordered[k:]
    for smi in feedback["canonical_smiles"].astype(str):
        keep.append({"smiles":smi,"entry":r})
    # Store no historical score: it will be recomputed jointly in the next round.
    keep.sort(key=lambda m:(m["entry"],m["smiles"]))
    return keep,k


def active_learning_track(
    initial_corpus: list[str],
    generate_fn: Callable[[list[str], int], list[str]],
    preference: str,
    models_dir: str | Path,
    rounds: int = DEFAULT_ROUNDS,
    sample_n: int = 10000,
    dv_min: Optional[float] = DEFAULT_DV_MIN,
    tdec_min: Optional[float] = DEFAULT_TDEC_MIN,
    feedback_fraction: float = DEFAULT_FEEDBACK_FRACTION,
    use_capr: bool = True,
    update_corpus: bool = True,
    n_scan: int = 501,
    seed: int = 42,
    progress_callback=None,
    cancel_callback=None,
    checkpoint_callback=None,
    resume_state=None,
    round_review_callback=None,
) -> dict:
    """One preference track for `rounds` rounds.

    Each round, candidates and incumbents share one normalization/ranking
    reference. Up to k = feedback_fraction x corpus size new candidates replace
    the same number of lowest-ranked incumbents, but only when they exceed the
    incumbent replacement-boundary score. Corpus size remains fixed.
    """
    random.seed(seed)
    initial = list(dict.fromkeys(s for s in initial_corpus if s))
    track = str(preference).lower()
    if track.startswith("dv"):
        pref_key = "Dv"
    elif track.startswith("tdec"):
        pref_key = "Tdec"
    else:
        pref_key = "Balanced"

    if resume_state:
        if resume_state.get('initial_corpus_size')!=len(initial):
            raise RuntimeError('Cannot resume feedback: initial corpus size differs')
        members=[dict(m) for m in resume_state['members']]
        capr_weights=dict(resume_state.get('capr_context',{}).get('class_rep_weights',{}))
    else:
        members, capr_weights = _bootstrap_members(
            initial, pref_key, models_dir, dv_min, tdec_min, n_scan,
        )
    # Data-driven representative weights from the initial-corpus CAPR scan; handed
    # to the optional preference-aware graph-generator phase. Lagged
    # by one round: round r uses the weights scanned on the initial corpus
    # (r=1) or round r-1 candidates.
    capr_context = {"class_rep_weights": dict(capr_weights), "preference": pref_key}
    k_replace = max(1, int(np.floor(len(members) * feedback_fraction)))

    round_dfs, eligible_dfs, feedback_dfs, predicted_parts, raw_parts = [], [], [], [], []
    metrics = []
    seen = set(initial)
    start_round=1
    if resume_state:
        start_round=int(resume_state['completed_units'])+1
        seen=set(resume_state['seen'])
        metrics=list(resume_state['metrics'])
        capr_context.update(resume_state['capr_context'])
        checkpoint_dir=Path(resume_state['checkpoint_dir'])
        groups={'round_dfs':round_dfs,'eligible_dfs':eligible_dfs,
                'feedback_dfs':feedback_dfs,'predicted_parts':predicted_parts,'raw_parts':raw_parts}
        for group,arr in groups.items():
            for r_old in range(1,start_round):
                old=checkpoint_dir/f'{group}_{r_old:03d}.csv'
                if old.is_file() and old.stat().st_size>1:
                    try: arr.append(pd.read_csv(old))
                    except pd.errors.EmptyDataError: pass
    def _event(phase,**payload):
        if progress_callback is not None: progress_callback(phase,**payload)
    def _cancel():
        if cancel_callback is not None: cancel_callback()

    for r in range(start_round, rounds + 1):
        _cancel()
        _event('fine_tuning_and_sampling',round=r,raw_attempts=sum(int(m.get('raw_generated',0)) for m in metrics))
        corpus_smiles = [m["smiles"] for m in members]
        if callable(generate_fn):
            sig = inspect.signature(generate_fn)
            if "capr_context" in sig.parameters:
                raw = generate_fn(corpus_smiles, sample_n, capr_context=capr_context)
            else:
                raw = generate_fn(corpus_smiles, sample_n)
        else:
            raw = list(generate_fn or [])
        _cancel()
        _event('predicting',round=r,raw_attempts=sum(int(m.get('raw_generated',0)) for m in metrics)+len(raw))
        # Preserve every raw attempt, including blanks and exact duplicates.
        raw_attempts = ["" if s is None else str(s) for s in raw]
        raw_parts.append(pd.DataFrame({"round": [r]*len(raw_attempts), "smiles": raw_attempts}))

        pred = predict_candidates(raw_attempts, models_dir)
        if len(pred):
            pred = pred[~pred["canonical_smiles"].isna()]
            pred = pred[~pred["canonical_smiles"].astype(str).isin(seen)]
            seen |= set(pred["canonical_smiles"].astype(str))
        pred = add_lcb_columns(pred.copy()) if len(pred) else pred
        if len(pred):
            pred["round"] = r
            pred["preference"] = pref_key
            predicted_parts.append(pred)

        _cancel()
        _event('capr_ranking',round=r,valid_unique=sum(int(m.get('novel_predicted',0)) for m in metrics)+len(pred))
        # Score incumbents and new candidates together on the same round-specific
        # normalization scale. This avoids comparing historical scores from
        # independently normalized pools.
        incumbents = predict_candidates([m["smiles"] for m in members], models_dir)
        if len(incumbents): incumbents = add_lcb_columns(incumbents)
        candidate_pool = pred.copy()
        if len(candidate_pool) and constraints_active(dv_min,tdec_min):
            candidate_pool = candidate_pool[constraints_mask(candidate_pool,dv_min,tdec_min)].copy()
        combined = pd.concat([incumbents,candidate_pool],ignore_index=True)
        combined = combined.drop_duplicates(subset=["canonical_smiles"],keep="first") if len(combined) else combined
        k_target = min(k_replace, len(candidate_pool))
        combined_ranked = _select_pool(combined, models_dir, None, None, pref_key, n_scan,
                                       top_k=max(1,k_target) if len(combined) else None)
        eligible = pd.DataFrame()
        if len(combined_ranked):
            new_weights = dict(combined_ranked.attrs.get("class_rep_weights", {}))
            if new_weights: capr_context["class_rep_weights"] = new_weights
            candidate_keys=set(candidate_pool["canonical_smiles"].astype(str)) if len(candidate_pool) else set()
            ranked=combined_ranked[combined_ranked["canonical_smiles"].astype(str).isin(candidate_keys)].copy()
            ranked=ranked.sort_values("capr_rank").reset_index(drop=True)
            eligible=ranked.copy()
            if use_capr and len(ranked):
                # Only insert a new candidate if it outranks the incumbent at
                # the replacement boundary on this SAME combined-pool scale.
                incumbent_keys=set(incumbents["canonical_smiles"].astype(str)) if len(incumbents) else set()
                incumbent_rows=combined_ranked[combined_ranked["canonical_smiles"].astype(str).isin(incumbent_keys)]
                if len(incumbent_rows):
                    incumbent_scores=pd.to_numeric(incumbent_rows["preference_score"],errors="coerce").dropna().sort_values()
                    boundary_idx=min(k_replace,len(incumbent_scores))-1
                    if boundary_idx>=0:
                        cutoff=float(incumbent_scores.iloc[boundary_idx])
                        eligible=ranked[pd.to_numeric(ranked["preference_score"],errors="coerce")>cutoff].copy()
                        eligible=eligible.sort_values("capr_rank").reset_index(drop=True)
        else:
            ranked=pd.DataFrame(columns=["canonical_smiles","preference_score","capr_score"])
            eligible=ranked.copy()
        if len(ranked):
            ranked["round"] = r
            ranked["preference"] = pref_key
        if len(eligible):
            eligible["round"] = r
            eligible["preference"] = pref_key

        selection_pool = eligible if use_capr else ranked
        k = min(k_replace, len(selection_pool))
        if k > 0:
            if use_capr:
                feedback = selection_pool.head(k).copy()
            else:
                feedback = selection_pool.sample(n=k, random_state=seed + r).copy()
        else:
            feedback = pd.DataFrame(columns=ranked.columns if len(ranked) else
                                    ["canonical_smiles", "capr_score"])
        if len(feedback):
            feedback["round"] = r
            feedback["preference"] = pref_key

        replaced = 0
        if update_corpus:
            members, replaced = _replace_members(members, feedback, combined_ranked, r)

        round_dfs.append(ranked)
        eligible_dfs.append(eligible)
        feedback_dfs.append(feedback)

        hv = None
        if len(candidate_pool):
            ref = (dv_min if dv_min is not None else 0.0,
                   tdec_min if tdec_min is not None else 0.0)
            hv = hypervolume_2d(
                candidate_pool[["Dv_pred", "Tdec_pred"]].to_numpy(float), ref=ref)

        metrics.append({
            "preference": pref_key,
            "round": r,
            "raw_generated": len(raw_attempts),
            "novel_predicted": int(len(pred)) if len(pred) else 0,
            "ranked": int(len(ranked)) if len(ranked) else 0,
            "replacement_eligible": int(len(eligible)) if len(eligible) else 0,
            "feedback_selected": int(len(feedback)),
            "replaced": replaced,
            "replacement_shortfall": max(0, k_replace - replaced),
            "next_corpus_size": len(members),
            "hypervolume": hv,
            "mean_Dv": float(candidate_pool["Dv_pred"].mean()) if len(candidate_pool) else None,
            "mean_Tdec": float(candidate_pool["Tdec_pred"].mean()) if len(candidate_pool) else None,
            "mean_Dv_lcb": float(candidate_pool["Dv_lcb"].mean()) if len(candidate_pool) else None,
            "mean_Tdec_lcb": float(candidate_pool["Tdec_lcb"].mean()) if len(candidate_pool) else None,
            "top10_mean_Dv": float(ranked.head(10)["Dv_pred"].mean()) if len(ranked) else None,
            "top10_mean_Tdec": float(ranked.head(10)["Tdec_pred"].mean()) if len(ranked) else None,
            "feedback_mean_Dv": float(feedback["Dv_pred"].mean()) if len(feedback) else None,
            "feedback_mean_Tdec": float(feedback["Tdec_pred"].mean()) if len(feedback) else None,
        })
        _event('round_complete',round=r,completed_units=r,
               raw_attempts=sum(int(m.get('raw_generated',0)) for m in metrics),
               valid_unique=sum(int(m.get('novel_predicted',0)) for m in metrics),
               feasible=sum(int(m.get('ranked',0)) for m in metrics))
        if round_review_callback is not None:
            # The advisory result is logged by the caller; scientific settings
            # remain fixed unless the caller explicitly opts into bounded
            # operational budget changes.
            new_n=round_review_callback(dict(metrics[-1]),r)
            if isinstance(new_n,int) and 100<=new_n<=10000:
                sample_n=new_n
        if checkpoint_callback is not None:
            checkpoint_callback({'completed_units':r,'members':members,'seen':sorted(seen),
              'metrics':metrics,'capr_context':capr_context,
              'initial_corpus_size':len(initial)},
              {'round_dfs':ranked.copy(),
               'eligible_dfs':eligible.copy(),
               'feedback_dfs':feedback.copy(),
               'predicted_parts':pred.copy(),
               'raw_parts':raw_parts[-1] if raw_parts else pd.DataFrame()})
        _cancel()
        print(f"[{pref_key} R{r}] raw_attempts={len(raw_attempts)} ranked_new={int(len(ranked)) if len(ranked) else 0} "
              f"eligible={int(len(eligible)) if len(eligible) else 0} feedback={len(feedback)} replaced={replaced} "
              f"hv={hv if hv is None else round(hv, 1)} corpus={len(members)}", flush=True)

    return {
        "preference": pref_key,
        "rounds": rounds,
        "metrics": pd.DataFrame(metrics),
        "ranked_all": pd.concat(round_dfs, ignore_index=True) if round_dfs else pd.DataFrame(),
        "replacement_eligible_all": pd.concat(eligible_dfs, ignore_index=True) if eligible_dfs else pd.DataFrame(),
        "feedback_all": pd.concat(feedback_dfs, ignore_index=True) if feedback_dfs else pd.DataFrame(),
        "predicted_all": pd.concat(predicted_parts, ignore_index=True) if predicted_parts else pd.DataFrame(),
        "raw_all": pd.concat(raw_parts, ignore_index=True) if raw_parts else pd.DataFrame(),
        "final_corpus_size": len(members),
    }


def run_all_preferences(
    initial_corpus: list[str],
    generate_fn,  # callable g(corpus, n) or {preference: callable} (preference-aware)
    models_dir: str | Path,
    rounds: int = DEFAULT_ROUNDS,
    sample_n: int = 10000,
    dv_min: Optional[float] = DEFAULT_DV_MIN,
    tdec_min: Optional[float] = DEFAULT_TDEC_MIN,
    feedback_fraction: float = DEFAULT_FEEDBACK_FRACTION,
    use_capr: bool = True,
    update_corpus: bool = True,
    n_scan: int = 501,
    seed: int = 42,
) -> dict:
    """Run the Dv / Balanced / Tdec tracks (sequential)."""
    tracks = {}
    for pref in PREFERENCES:
        fn = generate_fn[pref] if isinstance(generate_fn, dict) else generate_fn
        tracks[pref] = active_learning_track(
            initial_corpus, fn, pref, models_dir,
            rounds=rounds, sample_n=sample_n, dv_min=dv_min, tdec_min=tdec_min,
            feedback_fraction=feedback_fraction,
            use_capr=use_capr, update_corpus=update_corpus,
            n_scan=n_scan, seed=seed,
        )
    return tracks
