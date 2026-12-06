"""
Scaffold-grouped data splitting with explicit leakage guarantees.

A Bemis-Murcko scaffold is the grouping unit; acyclic / scaffold-less molecules
become singleton groups keyed by canonical SMILES. Whole groups are assigned by
a stratified greedy partition that balances the target distribution, so no
structural group ever crosses a train/validation/test boundary. Splits are
frozen to JSON once and shared by every downstream stage.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

from config import SPLIT_DIR, SPLIT_SEED, TEST_SIZE, N_OUTER_FOLDS

BIN_WIDTH = {"Td": 50.0, "Dv": 250.0}


def scaffold_key(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
    except Exception:
        sc = ""
    if sc:
        return "sc::" + sc
    return "single::" + Chem.MolToSmiles(m, canonical=True)


def get_groups(df: pd.DataFrame) -> list[str]:
    return [scaffold_key(s) for s in df["SMILES"]]


def target_bins(y: np.ndarray, target: str) -> np.ndarray:
    w = BIN_WIDTH[target]
    return np.floor(y / w).astype(int)


def _greedy_assign(group_ids, bins, rng, n_parts, target_frac=None):
    """Assign whole groups; largest first, minimise per-bin imbalance."""
    uniq = {}
    for i, g in enumerate(group_ids):
        uniq.setdefault(g, []).append(i)
    ginfo = []
    for g, idxs in uniq.items():
        b = int(np.bincount(bins[idxs]).argmax())
        ginfo.append((g, idxs, len(idxs), b))
    rng.shuffle(ginfo)
    ginfo.sort(key=lambda x: -x[2])

    part_bins = [dict() for _ in range(n_parts)]
    part_count = [0] * n_parts
    labels = np.full(len(group_ids), -1, dtype=int)
    for g, idxs, size, b in ginfo:
        if target_frac is None:
            scores = [part_bins[p].get(b, 0) * 100000 + part_count[p]
                      for p in range(n_parts)]
        else:
            total_after = sum(part_count) + size
            scores = []
            for p in range(n_parts):
                counts = list(part_count)
                counts[p] += size
                scores.append(sum(abs(counts[q] / total_after - target_frac[q])
                                  for q in range(n_parts)))
        p = int(np.argmin(scores))
        for i in idxs:
            labels[i] = p
        part_bins[p][b] = part_bins[p].get(b, 0) + size
        part_count[p] += size
    return labels


def make_external_test(df, groups, target, seed=SPLIT_SEED, test_size=TEST_SIZE):
    rng = np.random.default_rng(seed)
    y = df[TARGET_COL(target)].to_numpy(dtype=float)
    bins = target_bins(y, target)
    labels = _greedy_assign(groups, bins, rng, 2,
                            target_frac=[test_size, 1 - test_size])
    test_idx = np.where(labels == 0)[0]
    dev_idx = np.where(labels == 1)[0]
    return np.sort(dev_idx), np.sort(test_idx)


def TARGET_COL(target):
    from config import TARGETS
    return TARGETS[target]["col"]


def make_outer_folds(df, groups, dev_idx, target, n_splits=N_OUTER_FOLDS, seed=SPLIT_SEED):
    rng = np.random.default_rng(seed + 17)
    col = TARGET_COL(target)
    y = df[col].to_numpy(dtype=float)
    # assign groups only within the development subset (local indexing)
    g_dev = [groups[i] for i in dev_idx]
    bins_dev = target_bins(y[dev_idx], target)
    labels = _greedy_assign(g_dev, bins_dev, rng, n_splits)
    folds = []
    for k in range(n_splits):
        val_local = np.where(labels == k)[0]
        train_local = np.where(labels != k)[0]
        folds.append((np.sort(dev_idx[train_local]), np.sort(dev_idx[val_local])))
    return folds


def inner_folds_for_subset(subset_idx, groups, y, target, n_splits, seed):
    rng = np.random.default_rng(seed)
    g_sub = [groups[i] for i in subset_idx]
    bins = target_bins(y[subset_idx], target)
    labels = _greedy_assign(g_sub, bins, rng, n_splits)
    out = []
    for k in range(n_splits):
        val_local = np.where(labels == k)[0]
        train_local = np.where(labels != k)[0]
        out.append((subset_idx[train_local], subset_idx[val_local]))
    return out


def build_splits(df, target, n_repeats=3, n_folds=N_OUTER_FOLDS):
    groups = get_groups(df)
    n_groups = len(set(groups))
    dev_idx, test_idx = make_external_test(df, groups, target)
    repeats = []
    for rep in range(n_repeats):
        folds = make_outer_folds(df, groups, dev_idx, target,
                                 n_splits=n_folds, seed=SPLIT_SEED + 101 * rep)
        repeats.append([{"train": tr.tolist(), "val": va.tolist()}
                        for tr, va in folds])
    payload = {
        "target": target, "n": len(df), "n_groups": n_groups,
        "n_repeats": n_repeats, "n_folds": n_folds, "groups": groups,
        "dev_idx": dev_idx.tolist(), "test_idx": test_idx.tolist(),
        "outer_folds": repeats,
    }
    _assert_no_leakage(df, groups, payload)
    out = SPLIT_DIR / f"splits_{target}.json"
    with open(out, "w") as f:
        json.dump(payload, f)
    _summarise(df, target, payload)
    return payload


def load_splits(target):
    path = SPLIT_DIR / f"splits_{target}.json"
    if not path.exists():
        raise FileNotFoundError(f"run make_splits first ({path})")
    with open(path) as f:
        return json.load(f)


def _assert_no_leakage(df, groups, payload):
    test = set(payload["test_idx"])
    assert not (set(payload["dev_idx"]) & test), "dev/test overlap"
    dev_g = {groups[i] for i in payload["dev_idx"]}
    test_g = {groups[i] for i in payload["test_idx"]}
    assert not (dev_g & test_g), "group leaks across dev/test"
    for repeat in payload["outer_folds"]:
        for fold in repeat:
            tr, va = set(fold["train"]), set(fold["val"])
            assert not (tr & va)
            gtr = {groups[i] for i in tr}
            gva = {groups[i] for i in va}
            assert not (gtr & gva), "group leaks within outer fold"
    assert df["SMILES"].nunique() == len(df)


def _summarise(df, target, payload):
    col = TARGET_COL(target)
    y = df[col].to_numpy()
    dev, test = payload["dev_idx"], payload["test_idx"]
    print(f"[{target}] n={payload['n']}, scaffold groups={payload['n_groups']}")
    print(f"  dev={len(dev)} (mean {y[dev].mean():.1f}, sd {y[dev].std():.1f}) | "
          f"test={len(test)} (mean {y[test].mean():.1f}, sd {y[test].std():.1f})")
