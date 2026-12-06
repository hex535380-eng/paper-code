"""
RDKit 2D descriptor generation and fold-local preprocessing.

Only one descriptor family is used in this study: the full set of RDKit 2D/1D
molecular descriptors (217 in the installed RDKit). They are molecule-intrinsic
and deterministic, so the raw matrix is generated once and cached. Every
distribution-dependent transform (constant-column removal, imputation, scaling)
is fit only on the training fold inside a Pipeline, preventing leakage.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

from config import DATA_RAW, TARGETS

_DESC_NAMES = [name for name, _ in Descriptors._descList]


def descriptor_names() -> list[str]:
    return list(_DESC_NAMES)


def mol_from_smiles(smi: str):
    return Chem.MolFromSmiles(smi)


def load_target(target: str) -> pd.DataFrame:
    """Load one curated dataset with structural sanity assertions."""
    spec = TARGETS[target]
    df = pd.read_csv(DATA_RAW / spec["file"], encoding="utf-8-sig")
    assert df["SMILES"].isna().sum() == 0
    assert df[spec["col"]].isna().sum() == 0
    assert df["SMILES"].nunique() == len(df), "duplicate SMILES"
    for smi in df["SMILES"]:
        m = mol_from_smiles(smi)
        assert m is not None, f"unparseable SMILES: {smi}"
    return df.reset_index(drop=True)


def rdkit2d_matrix(smiles_list) -> tuple[np.ndarray, list[str]]:
    """Compute the full 217-column RDKit2D matrix; failures -> NaN."""
    X = np.zeros((len(smiles_list), len(_DESC_NAMES)), dtype=np.float64)
    for i, smi in enumerate(smiles_list):
        m = mol_from_smiles(smi)
        for j, name in enumerate(_DESC_NAMES):
            try:
                v = getattr(Descriptors, name)(m)
            except Exception:
                v = np.nan
            X[i, j] = np.nan if v is None else v
    X = np.nan_to_num(X, nan=np.nan, posinf=np.nan, neginf=np.nan)
    return X, list(_DESC_NAMES)


def build_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    return rdkit2d_matrix(df["SMILES"].tolist())


def get_feature_matrix(df: pd.DataFrame, target: str):
    """Disk-cached deterministic raw descriptor matrix (no preprocessing)."""
    cache = DATA_RAW.parent / f"feature_rdkit2d_{target}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["X"], list(z["names"])
    X, names = build_feature_matrix(df)
    np.savez(cache, X=X, names=np.array(names, dtype=object))
    return X, names


# Fold-local preprocessing steps (reused by every Pipeline). Fit on train only.
def preprocessing_steps():
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import RobustScaler
    return [
        ("const", VarianceThreshold(0.0)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", RobustScaler()),
    ]
