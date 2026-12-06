from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def norm01(x, direction='max'):
    a = pd.to_numeric(pd.Series(x), errors='coerce').astype(float)
    if a.notna().sum() == 0:
        return pd.Series(np.zeros(len(a)), index=a.index)
    lo, hi = np.nanpercentile(a, 5), np.nanpercentile(a, 95)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = np.nanmin(a), np.nanmax(a)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        y = pd.Series(np.zeros(len(a)), index=a.index)
    else:
        y = ((a - lo) / (hi - lo)).clip(0, 1)
    if direction == 'min':
        y = 1 - y
    return y.fillna(0.0)


def apply_constraints(df, constraints):
    mask = pd.Series(True, index=df.index)
    for c in constraints:
        if not c.get('enabled', True):
            continue
        col = c.get('column'); op = c.get('op', '>='); thr = float(c.get('threshold', 0))
        if col not in df.columns:
            mask &= False
            continue
        val = pd.to_numeric(df[col], errors='coerce')
        if op == '>=': mask &= val >= thr
        elif op == '<=': mask &= val <= thr
        elif op == '>': mask &= val > thr
        elif op == '<': mask &= val < thr
        elif op == '==': mask &= val == thr
        else: mask &= False
    return mask.fillna(False)


def _ranks_from_score(df, score):
    z_main = df['z_main'].to_numpy(float)
    z_aux = df['z_aux'].to_numpy(float)
    order = np.lexsort((-z_aux, -z_main, -np.asarray(score, dtype=float)))
    ranks = np.empty(len(df), dtype=int)
    ranks[order] = np.arange(1, len(df) + 1)
    return ranks, order


def _largest_segment(weights, step):
    weights = np.asarray(weights, dtype=float)
    if weights.size == 0:
        return np.nan, np.nan, 0
    a = b = weights[0]
    best_a = best_b = weights[0]
    cur_len = best_len = 1
    for prev, cur in zip(weights[:-1], weights[1:]):
        if abs((cur - prev) - step) <= step * 1.5:
            b = cur; cur_len += 1
        else:
            if cur_len > best_len:
                best_a, best_b, best_len = a, b, cur_len
            a = b = cur; cur_len = 1
    if cur_len > best_len:
        best_a, best_b, best_len = a, b, cur_len
    return float(best_a), float(best_b), int(best_len)


def _label_from_w(w, w_low, w_high, aux_label, main_label):
    if w <= w_low:
        return aux_label
    if w >= w_high:
        return main_label
    return 'Balanced'


def _ensure_key(df: pd.DataFrame) -> pd.Series:
    if 'canonical_smiles' in df.columns:
        return df['canonical_smiles'].astype(str)
    if 'SMILES' in df.columns:
        return df['SMILES'].astype(str)
    return pd.Series([f'row_{i}' for i in range(len(df))], index=df.index)


def capr_rank(
    df,
    main='Dv_pred',
    aux='Tdec_pred',
    main_dir='max',
    aux_dir='max',
    preference='Balanced',
    n_scan=501,
    w_low=0.33,
    w_high=0.67,
    top_k=None,
    feedback_fraction=0.5,
):
    res = df.copy().reset_index(drop=True)
    if res.empty:
        for c in ['z_main','z_aux','capr_score','capr_rank','CAPR_feedback','representative_weight','capr_label']:
            if c not in res.columns:
                res[c] = pd.Series(dtype=float if c!='capr_label' else str)
        return res
    if main not in res.columns or aux not in res.columns:
        raise KeyError(f'CAPR objectives are missing: main={main}, aux={aux}; available={list(res.columns)}')
    res['z_main'] = norm01(res[main], main_dir)
    res['z_aux'] = norm01(res[aux], aux_dir)
    aux_label = f'{aux.replace("_pred", "")}-preferred'
    main_label = f'{main.replace("_pred", "")}-preferred'
    n_scan = max(11, int(n_scan))
    weights = np.linspace(0, 1, n_scan)
    step = float(weights[1] - weights[0]) if len(weights) > 1 else 1.0
    score_matrix = weights.reshape(1, -1) * res['z_main'].to_numpy().reshape(-1, 1) + (1 - weights.reshape(1, -1)) * res['z_aux'].to_numpy().reshape(-1, 1)
    rank_matrix = np.zeros_like(score_matrix, dtype=int)
    for j in range(n_scan):
        rank_matrix[:, j], _ = _ranks_from_score(res, score_matrix[:, j])
    if top_k is None:
        top_k = max(1, int(np.ceil(len(res) * float(feedback_fraction))))
    top_k = min(max(1, int(top_k)), len(res))
    top_mask = rank_matrix <= top_k
    starts, ends, widths, reps, best_ws, best_ranks, freqs = [], [], [], [], [], [], []
    for i in range(len(res)):
        active_w = weights[top_mask[i]]
        if active_w.size:
            a, b, _ = _largest_segment(active_w, step)
            rep = float((a + b) / 2)
            width = float(b - a)
        else:
            a = b = width = np.nan
            rep = float(weights[int(np.argmin(rank_matrix[i]))])
        starts.append(a); ends.append(b); widths.append(width); reps.append(rep)
        best_ws.append(float(weights[int(np.argmin(rank_matrix[i]))]))
        best_ranks.append(int(rank_matrix[i].min()))
        freqs.append(float(top_mask[i].mean()))
    res['dominant_interval_start'] = starts
    res['dominant_interval_end'] = ends
    res['dominant_interval_width'] = widths
    res['representative_weight'] = reps
    res['best_weight'] = best_ws
    res['best_rank'] = best_ranks
    res['topk_frequency'] = freqs
    res['capr_label'] = [_label_from_w(w, float(w_low), float(w_high), aux_label, main_label) for w in res['representative_weight']]

    # Paper-style class representative weights: median representative weight within each class.
    default_class_weights = {aux_label: 0.15, 'Balanced': 0.50, main_label: 0.85}
    class_weights = {}
    for lab in [aux_label, 'Balanced', main_label]:
        vals = pd.to_numeric(res.loc[res['capr_label'] == lab, 'representative_weight'], errors='coerce').dropna()
        class_weights[lab] = float(vals.median()) if len(vals) else default_class_weights[lab]
    res['class_rep_weight'] = res['capr_label'].map(class_weights).astype(float)
    res['preference_mode'] = preference
    # Base CAPR score is class-specific (kept for reporting/figures).
    res['capr_score'] = res['class_rep_weight'] * res['z_main'] + (1 - res['class_rep_weight']) * res['z_aux']
    res['balance_min_norm'] = res[['z_main', 'z_aux']].min(axis=1)

    # Preference-directed final score: the preference must actually rotate the
    # selection axis. Using the class-based score as the common primary key
    # would leave the ordering identical across preferences.
    w_main = float(class_weights[main_label])
    w_aux = float(class_weights[aux_label])
    pref = str(preference).lower()
    if pref.startswith('dv') or pref.startswith('main'):
        res['preference_score'] = w_main * res['z_main'] + (1.0 - w_main) * res['z_aux']
        sort_cols = ['preference_score', 'z_main', 'z_aux']
    elif pref.startswith('tdec') or pref.startswith('aux'):
        res['preference_score'] = w_aux * res['z_main'] + (1.0 - w_aux) * res['z_aux']
        sort_cols = ['preference_score', 'z_aux', 'z_main']
    else:
        res['preference_score'] = res['balance_min_norm']
        sort_cols = ['balance_min_norm', 'z_main', 'z_aux']
    res = res.sort_values(sort_cols, ascending=[False] * len(sort_cols)).reset_index(drop=True)
    res['capr_rank'] = np.arange(1, len(res) + 1)
    res['CAPR_feedback'] = res['capr_rank'] <= top_k
    res.attrs['class_rep_weights'] = class_weights
    return res


def capr_sensitivity(ranked, main='Dv_pred', aux='Tdec_pred', preference='Balanced', base_feedback_fraction=0.5):
    if ranked is None or ranked.empty or 'representative_weight' not in ranked.columns:
        return pd.DataFrame(columns=['W_LOW','W_HIGH','topk_overlap_ratio','topk_jaccard','class_consistency','rank_spearman'])
    base = ranked.copy().reset_index(drop=True)
    base['__key__'] = _ensure_key(base)
    base_top = set(base.loc[base['CAPR_feedback'], '__key__'].astype(str))
    base_rank_map = base.set_index('__key__')['capr_rank'].astype(float)
    aux_label = f'{aux.replace("_pred", "")}-preferred'
    main_label = f'{main.replace("_pred", "")}-preferred'
    rows=[]
    for wl in np.round(np.linspace(0.25, 0.45, 41), 3):
        wh = 1 - wl
        tmp = base.copy()
        tmp['tmp_label'] = [_label_from_w(w, wl, wh, aux_label, main_label) for w in tmp['representative_weight']]
        tmp_ranked = capr_rank(tmp.drop(columns=[c for c in ['__key__'] if c in tmp.columns]), main=main, aux=aux, preference=preference, n_scan=101, w_low=wl, w_high=wh, feedback_fraction=base_feedback_fraction)
        tmp_ranked['__key__'] = _ensure_key(tmp_ranked)
        top = set(tmp_ranked.loc[tmp_ranked['CAPR_feedback'], '__key__'].astype(str))
        union = base_top | top
        rho = np.nan
        tmp_rank_map = tmp_ranked.set_index('__key__')['capr_rank'].astype(float)
        common = base_rank_map.index.intersection(tmp_rank_map.index)
        if len(common) >= 3:
            try:
                rho = float(spearmanr(base_rank_map.loc[common], tmp_rank_map.loc[common]).correlation)
            except Exception:
                rho = np.nan
        base_label_map = base.set_index('__key__')['capr_label'].astype(str)
        tmp_label_map = tmp.set_index('__key__')['tmp_label'].astype(str)
        common_lab = base_label_map.index.intersection(tmp_label_map.index)
        consistency = float((base_label_map.loc[common_lab].values == tmp_label_map.loc[common_lab].values).mean()) if len(common_lab) else np.nan
        rows.append({'W_LOW': float(wl), 'W_HIGH': float(wh),
                     'topk_overlap_ratio': len(base_top & top) / max(1, len(base_top)),
                     'topk_jaccard': len(base_top & top) / max(1, len(union)),
                     'class_consistency': consistency,
                     'rank_spearman': rho})
    return pd.DataFrame(rows)


def select_feedback(df, feedback_fraction=0.5, min_feedback=5):
    if df.empty:
        return df.copy()
    n = max(int(min_feedback), int(np.ceil(len(df) * float(feedback_fraction))))
    n = min(n, len(df))
    out = df.sort_values('capr_rank').head(n).copy()
    out['feedback_selected'] = True
    out['feedback_reason'] = f'top_{float(feedback_fraction):.2f}_by_CAPR_score'
    return out
