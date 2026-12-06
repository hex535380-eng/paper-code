from __future__ import annotations

from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
except Exception:  # pragma: no cover
    Chem = None
    MurckoScaffold = None


def random_split_indices(n: int, test_size: float = 0.2, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.arange(n)
    train_idx, test_idx = train_test_split(idx, test_size=test_size, random_state=random_state)
    return np.array(train_idx), np.array(test_idx)


def smiles_to_scaffold(smiles: str) -> str:
    if Chem is None or MurckoScaffold is None:
        raise ImportError("RDKit is required for scaffold split.")
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return "INVALID"
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    return scaffold if scaffold else str(smiles)


def scaffold_split_indices(clean_df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    scaffolds = clean_df["canonical_smiles"].map(smiles_to_scaffold).values
    scaffold_to_indices = {}
    for i, scaf in enumerate(scaffolds):
        scaffold_to_indices.setdefault(scaf, []).append(i)

    rng = np.random.default_rng(random_state)
    groups = list(scaffold_to_indices.values())
    rng.shuffle(groups)
    groups = sorted(groups, key=len, reverse=True)

    target_test = int(round(len(clean_df) * test_size))
    test_idx = []
    train_idx = []
    for g in groups:
        if len(test_idx) < target_test:
            test_idx.extend(g)
        else:
            train_idx.extend(g)
    if len(train_idx) == 0 or len(test_idx) == 0:
        return random_split_indices(len(clean_df), test_size=test_size, random_state=random_state) + (pd.DataFrame(),)

    report = pd.DataFrame({
        "canonical_smiles": clean_df["canonical_smiles"],
        "scaffold": scaffolds,
        "split": ["test" if i in set(test_idx) else "train" for i in range(len(clean_df))],
    })
    return np.array(train_idx), np.array(test_idx), report
