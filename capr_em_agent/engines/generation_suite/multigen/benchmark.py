"""Standard generative-model benchmark metrics (GuacaMol/MOSES-style, no neural embedding).

All metrics are computed from generated SMILES vs. a training set:
  validity, uniqueness, novelty, internal diversity (IntDiv1/IntDiv2),
  PAINS-filter pass rate, QED statistics (optional), and per-round aggregation.

SAScore is not used. These are structural/statistical metrics only; they do not
replace property validation.
"""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import QED
from rdkit.Chem import FilterCatalog
from rdkit.Chem import DataStructs
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

try:
    from rdkit.Chem.FilterCatalog import FilterCatalogParams
    _PAINS_PARAMS = FilterCatalogParams()
    _PAINS_PARAMS.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
    PAINS_CATALOG = FilterCatalog.FilterCatalog(_PAINS_PARAMS)
except Exception:  # pragma: no cover
    PAINS_CATALOG = None


def canonical(smiles: str):
    try:
        m = Chem.MolFromSmiles(str(smiles))
        if m is None:
            return None
        return Chem.MolToSmiles(m, canonical=True)
    except Exception:
        return None


def _morgan(mol, radius=2, nbits=1024):
    return rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)


def tanimoto(mol1, mol2, radius=2, nbits=1024):
    if mol1 is None or mol2 is None:
        return 0.0
    return DataStructs.TanimotoSimilarity(_morgan(mol1, radius, nbits), _morgan(mol2, radius, nbits))


def internal_diversity(smiles_list: Iterable[str], sample_size: int = 1000) -> dict:
    """IntDiv1 / IntDiv2 over Morgan fingerprints (sampled pairs for speed)."""
    mols = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(str(s))
        if m is not None:
            mols.append(m)
    n = len(mols)
    if n < 2:
        return {"int_div1": 0.0, "int_div2": 0.0, "n_pairs": 0}
    if n > sample_size:
        rng = np.random.RandomState(42)
        idx = rng.choice(n, size=sample_size, replace=False)
        mols = [mols[i] for i in idx]
        n = len(mols)
    sims = []
    for i in range(n):
        for j in range(i + 1, n):
            sims.append(tanimoto(mols[i], mols[j]))
    if not sims:
        return {"int_div1": 0.0, "int_div2": 0.0, "n_pairs": 0}
    sims = np.asarray(sims)
    # MOSES-style internal diversity over unordered pairs of distinct unique
    # valid molecules: IntDiv_p = 1 - mean(Tanimoto**p)**(1/p).
    div1 = float(1.0 - np.mean(sims))
    div2 = float(1.0 - np.sqrt(np.mean(np.square(sims))))
    return {"int_div1": round(div1, 5), "int_div2": round(div2, 5), "n_pairs": int(len(sims))}


def scaffold_diversity(valid_smiles: Iterable[str]) -> dict:
    """Fraction of distinct Bemis-Murcko scaffolds among valid molecules.

    A direct mode-collapse diagnostic: uniqueness counts distinct molecules,
    while scaffold_diversity counts distinct *frameworks* (a generator can have
    high uniqueness yet near-zero scaffold diversity if it only decorates one
    core). Acyclic molecules map to a single '(acyclic)' scaffold.
    """
    scaffolds = []
    for s in valid_smiles:
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            continue
        try:
            k = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m), canonical=True)
        except Exception:
            k = ""
        scaffolds.append(k if k else "(acyclic)")
    n = len(scaffolds)
    if n == 0:
        return {"scaffold_diversity": 0.0, "n_scaffolds": 0, "n_valid_for_scaffold": 0}
    return {"scaffold_diversity": round(len(set(scaffolds)) / n, 5),
            "n_scaffolds": int(len(set(scaffolds))), "n_valid_for_scaffold": int(n)}


def pains_pass_fraction(smiles_list: Iterable[str]) -> float:
    if PAINS_CATALOG is None:
        return float('nan')
    n_ok = 0
    n = 0
    for s in smiles_list:
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            continue
        n += 1
        if not PAINS_CATALOG.HasMatch(m):
            n_ok += 1
    return float(n_ok / n) if n else float('nan')


def qed_stats(smiles_list: Iterable[str]) -> dict:
    vals = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            continue
        try:
            vals.append(float(QED.qed(m)))
        except Exception:
            continue
    if not vals:
        return {"qed_mean": float('nan'), "qed_std": float('nan')}
    return {"qed_mean": round(float(np.mean(vals)), 4), "qed_std": round(float(np.std(vals)), 4)}


def evaluate_generated(generated: Iterable[str], train_smiles: Iterable[str] = (),
                       pretraining_smiles: Iterable[str] = ()) -> dict:
    """Evaluate raw attempts without filtering blanks, invalids or duplicates.

    Validity uses every attempted sample as denominator. Uniqueness and novelty
    use canonical valid structures. Diversity/scaffold metrics use unique valid
    structures to avoid conflating duplicate frequency with structural diversity.
    """
    attempts=[]
    for item in generated:
        if item is None or (isinstance(item,float) and np.isnan(item)):
            attempts.append("")
        else:
            attempts.append(str(item).strip())
    n_attempts=len(attempts)
    canons=[canonical(s) if s else None for s in attempts]
    valid=[c for c in canons if c is not None]
    n_valid=len(valid)
    unique=list(dict.fromkeys(valid))
    n_unique=len(unique)
    train_set={c for c in (canonical(s) for s in train_smiles if s) if c is not None}
    pretrain_set={c for c in (canonical(s) for s in pretraining_smiles if s) if c is not None}
    novel_domain=[c for c in unique if c not in train_set] if train_set else unique
    novel_pretrain=[c for c in unique if c not in pretrain_set] if pretrain_set else []
    novel_union=[c for c in unique if c not in (train_set | pretrain_set)] if (train_set or pretrain_set) else unique
    n_novel=len(novel_domain)
    div=internal_diversity(unique)
    scaf=scaffold_diversity(unique)
    counts=Counter()
    for smi in unique:
        mol=Chem.MolFromSmiles(smi)
        try:
            key=Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol),canonical=True) or "(acyclic)"
        except Exception:
            key="(acyclic)"
        counts[key]+=1
    if counts:
        probs=np.asarray(list(counts.values()),dtype=float)/sum(counts.values())
        entropy=float(-np.sum(probs*np.log(probs)))
        effective=float(np.exp(entropy))
    else:
        entropy=effective=0.0
    pain=pains_pass_fraction(unique)
    q=qed_stats(unique)
    return {
        "n_generated":int(n_attempts), "n_valid":int(n_valid),
        "n_unique":int(n_unique), "n_novel":int(n_novel),
        "validity":round(n_valid/n_attempts,5) if n_attempts else 0.0,
        "uniqueness":round(n_unique/n_valid,5) if n_valid else 0.0,
        "novelty":round(n_novel/n_unique,5) if n_unique else 0.0,
        "novelty_domain":round(n_novel/n_unique,5) if n_unique else 0.0,
        "novelty_pretraining":(round(len(novel_pretrain)/n_unique,5) if n_unique else 0.0) if pretrain_set else None,
        "novelty_union":round(len(novel_union)/n_unique,5) if n_unique else 0.0,
        "valid_unique_yield":round(n_unique/n_attempts,5) if n_attempts else 0.0,
        "novel_unique_yield":round(n_novel/n_attempts,5) if n_attempts else 0.0,
        **div, **scaf,
        "scaffold_entropy":round(entropy,5),
        "effective_scaffold_number":round(effective,5),
        "pains_pass_frac":round(pain,5) if not math.isnan(pain) else None,
        **q,
    }


def benchmark_track(raw_all=None, ranked_all=None, feedback_all=None,
                    train_smiles: Iterable[str] = (),
                    pretraining_smiles: Iterable[str] = ()) -> pd.DataFrame:
    """Per-round benchmark of one preference track.

    The `raw_generated` rows (all raw samples before any CAPR filtering) are
    the unbiased, publication-correct statistics; `capr_ranked` and
    `feedback_selected` are kept only as conditional, post-selection references.
    """
    rows = []
    train_smiles = list(train_smiles)
    pretraining_smiles = list(pretraining_smiles)
    if raw_all is not None and len(raw_all) and 'round' in raw_all.columns:
        for r, g in raw_all.groupby('round'):
            smi = g['smiles'].fillna('').astype(str).tolist()
            if not smi:
                continue
            m = evaluate_generated(smi, train_smiles, pretraining_smiles)
            m['round'] = int(r)
            m['set'] = 'raw_generated'
            rows.append(m)
    if ranked_all is not None and len(ranked_all) and 'round' in ranked_all.columns:
        for r, g in ranked_all.groupby('round'):
            smi = g['canonical_smiles'].dropna().astype(str).tolist()
            if not smi:
                continue
            m = evaluate_generated(smi, train_smiles, pretraining_smiles)
            m['round'] = int(r)
            m['set'] = 'capr_ranked'
            rows.append(m)
    if feedback_all is not None and len(feedback_all) and 'round' in feedback_all.columns:
        for r, g in feedback_all.groupby('round'):
            smi = g['canonical_smiles'].dropna().astype(str).tolist()
            if not smi:
                continue
            m = evaluate_generated(smi, train_smiles, pretraining_smiles)
            m['round'] = int(r)
            m['set'] = 'feedback_selected'
            rows.append(m)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)
