from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any
import pandas as pd

try:
    from rdkit import Chem
except Exception:  # pragma: no cover
    Chem = None


@dataclass
class CleaningReport:
    raw_rows: int
    rows_after_target_drop: int
    invalid_smiles: int
    unique_molecules: int
    duplicated_molecule_groups: int
    final_rows: int

    def as_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()


def canonicalize_smiles(smiles: str) -> Optional[str]:
    if Chem is None:
        raise ImportError("RDKit is required for SMILES canonicalization. Install RDKit before running the workflow.")
    if pd.isna(smiles):
        return None
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def clean_dataset(
    df: pd.DataFrame,
    smiles_col: str,
    target_col: str,
    id_col: Optional[str] = None,
    canonicalize: bool = True,
    remove_invalid: bool = True,
    merge_duplicates: bool = True,
) -> Tuple[pd.DataFrame, CleaningReport]:
    if smiles_col not in df.columns:
        raise ValueError(f"SMILES column '{smiles_col}' not found.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    work = df.copy()
    raw_rows = len(work)

    if id_col and id_col in work.columns:
        work["sample_id"] = work[id_col].astype(str)
    else:
        work["sample_id"] = [f"sample_{i:05d}" for i in range(len(work))]

    work = work.dropna(subset=[smiles_col, target_col]).copy()
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
    work = work.dropna(subset=[target_col]).copy()
    rows_after_target_drop = len(work)

    if canonicalize:
        work["canonical_smiles"] = work[smiles_col].map(canonicalize_smiles)
    else:
        work["canonical_smiles"] = work[smiles_col].astype(str)

    invalid_smiles = int(work["canonical_smiles"].isna().sum())
    if remove_invalid:
        work = work.dropna(subset=["canonical_smiles"]).copy()

    duplicated_groups = int((work.groupby("canonical_smiles").size() > 1).sum()) if len(work) else 0

    if merge_duplicates:
        grouped = work.groupby("canonical_smiles", dropna=False)
        cleaned = grouped.agg(
            sample_id=("sample_id", lambda x: ";".join(map(str, x))),
            original_smiles=(smiles_col, "first"),
            n_records=(target_col, "size"),
            target_mean=(target_col, "mean"),
            target_std=(target_col, "std"),
        ).reset_index()
        cleaned[target_col] = cleaned["target_mean"]
        cleaned = cleaned.drop(columns=["target_mean"])
        cleaned["target_std"] = cleaned["target_std"].fillna(0.0)
    else:
        cleaned = work[["sample_id", smiles_col, "canonical_smiles", target_col]].copy()
        cleaned = cleaned.rename(columns={smiles_col: "original_smiles"})
        cleaned["n_records"] = 1
        cleaned["target_std"] = 0.0

    report = CleaningReport(
        raw_rows=raw_rows,
        rows_after_target_drop=rows_after_target_drop,
        invalid_smiles=invalid_smiles,
        unique_molecules=int(cleaned["canonical_smiles"].nunique()),
        duplicated_molecule_groups=duplicated_groups,
        final_rows=len(cleaned),
    )
    return cleaned.reset_index(drop=True), report
