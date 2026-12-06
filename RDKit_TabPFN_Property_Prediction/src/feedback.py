"""
Active feedback loop simulation (uncertainty-guided vs blind strategies).

Mimics the experimental design cycle: a small initially labelled set is grown
by repeatedly choosing a batch of molecules, "measuring" them (their held-out
true labels are revealed), and refitting. The same initial set and candidate
pool are used for every strategy, so the only difference is whether selection
uses the posterior uncertainty. We track how quickly each strategy accumulates
molecules that truly meet the quality threshold and the hit rate of each
selected batch, directly testing whether uncertainty-aware feedback mitigates
the bias of an imperfect predictor relative to greedy-point or random choice.
"""
from __future__ import annotations
import numpy as np

from model import build_tabpfn, posterior_outputs
from posterior import PosteriorResult
from screening import acquisition_scores


def _fit_posterior(X, y, X_pool, n_estimators, seed):
    pipe = build_tabpfn(n_estimators=n_estimators, random_state=seed)
    pipe.fit(X, y)
    return PosteriorResult.from_outputs(posterior_outputs(pipe, X_pool))


def run_feedback_loop(X, y, groups, target, threshold, strategies,
                      n_init=40, batch=10, n_rounds=15,
                      n_estimators=16, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    init_idx = rng.choice(n, size=n_init, replace=False)
    init_set = set(init_idx.tolist())

    state = {s: {"lab": set(init_set)} for s in strategies}
    rows = []

    for rnd in range(n_rounds + 1):
        for s in strategies:
            lab = np.array(sorted(state[s]["lab"]))
            n_hits = int(np.sum(y[lab] >= threshold))
            rows.append({
                "round": rnd, "strategy": s, "n_labeled": len(lab),
                "cum_hits": n_hits,
                "hit_fraction": n_hits / len(lab),
                "best_so_far": float(np.max(y[lab])),
            })
        if rnd == n_rounds:
            break

        for s in strategies:
            lab = np.array(sorted(state[s]["lab"]))
            pool = np.array([i for i in range(n) if i not in state[s]["lab"]])
            if len(pool) == 0:
                continue
            post = _fit_posterior(X[lab], y[lab], X[pool], n_estimators, seed)
            if s == "random":
                pick_local = rng.choice(len(pool), size=min(batch, len(pool)),
                                        replace=False)
            else:
                scores = acquisition_scores(post, threshold)[s]
                pick_local = np.argsort(-scores)[:batch]
            chosen = pool[pick_local]
            state[s]["lab"].update(chosen.tolist())
    return rows
