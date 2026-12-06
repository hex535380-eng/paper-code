# -*- coding: utf-8 -*-
"""
RDKit2D featurization for CAPR-EM-Agent.

This module computes RDKit2D descriptors strictly in the order frozen in
models/descriptor_schema.json. It also keeps a backward-compatible
`compute_features` API used by the CAPR agent and retraining utilities.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence, Tuple
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Descriptors
RDLogger.DisableLog("rdApp.*")

from .feature_schema import load_descriptor_schema, verify_current_rdkit_schema

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
SA_DIR = PROJECT_ROOT / "sa_score"

SA_AVAILABLE = False
if SA_DIR.exists():
    if str(SA_DIR) not in sys.path:
        sys.path.insert(0, str(SA_DIR))
    try:
        import sascorer  # type: ignore
        SA_AVAILABLE = True
    except Exception:
        SA_AVAILABLE = False


def get_rdkit_version() -> str:
    return str(rdBase.rdkitVersion)


def get_current_rdkit2d_descriptor_names() -> List[str]:
    return [name for name, _ in Descriptors.descList]


def canonicalize_smiles(smiles):
    if smiles is None:
        return None
    smiles = str(smiles).strip()
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def _descriptor_func_map():
    return {name: func for name, func in Descriptors.descList}


def _safe_descriptor_value(v):
    try:
        if v is None or not np.isfinite(v):
            return np.nan
        return float(v)
    except Exception:
        return np.nan


def _calculate_sascore_and_molwt(mol):
    sascore = np.nan
    if SA_AVAILABLE:
        try:
            sascore = float(sascorer.calculateScore(mol))  # type: ignore[name-defined]
        except Exception:
            sascore = np.nan
    try:
        molwt = float(Descriptors.MolWt(mol))
    except Exception:
        molwt = np.nan
    return sascore, molwt


def _schema_descriptor_names(schema):
    return list(schema.get("descriptor_names") or schema.get("feature_cols") or [])


def compute_rdkit2d_dataframe(smiles_list, schema_path, strict=True):
    """
    Compute RDKit2D features using the descriptor order frozen in descriptor_schema.json.

    Returns
    -------
    X : pd.DataFrame
        Features in exact training order.
    meta : pd.DataFrame
        SMILES validity, canonical SMILES, SAScore and MolWt.
    """
    schema_path = Path(schema_path)

    if strict:
        verify_current_rdkit_schema(schema_path, strict=True)

    schema = load_descriptor_schema(schema_path)
    descriptor_names = _schema_descriptor_names(schema)
    if not descriptor_names:
        raise RuntimeError("descriptor_schema.json contains no descriptor_names/feature_cols.")

    fmap = _descriptor_func_map()
    missing = [name for name in descriptor_names if name not in fmap]
    if missing:
        raise RuntimeError(
            "Current RDKit is missing descriptors required by the saved model schema: " + ", ".join(missing[:30])
        )

    rows = []
    records = []

    for smi in smiles_list:
        can = canonicalize_smiles(smi)

        if can is None:
            rows.append([np.nan] * len(descriptor_names))
            records.append({
                "input_smiles": smi,
                "canonical_smiles": None,
                "valid_smiles": False,
                "SAScore": np.nan,
                "MolWt": np.nan,
            })
            continue

        mol = Chem.MolFromSmiles(can)
        vals = []

        for name in descriptor_names:
            try:
                v = fmap[name](mol)
            except Exception:
                v = np.nan
            vals.append(_safe_descriptor_value(v))

        sascore, molwt = _calculate_sascore_and_molwt(mol)
        rows.append(vals)
        records.append({
            "input_smiles": smi,
            "canonical_smiles": can,
            "valid_smiles": True,
            "SAScore": sascore,
            "MolWt": molwt,
        })

    X = pd.DataFrame(rows, columns=descriptor_names)
    X = X.replace([np.inf, -np.inf], np.nan)
    meta = pd.DataFrame(records)

    return X, meta


def compute_features(
    smiles_list: Iterable[str],
    canonical: bool = True,
    descriptor_names: Sequence[str] | None = None,
    deduplicate: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Backward-compatible feature function.

    Returns a DataFrame with columns:
      SMILES, valid, ordered RDKit2D descriptors, SAScore, MolWt
    and the exact descriptor order used as ML inputs.
    """
    feature_cols = list(descriptor_names) if descriptor_names is not None else get_current_rdkit2d_descriptor_names()
    fmap = _descriptor_func_map()
    missing = [name for name in feature_cols if name not in fmap]
    if missing:
        raise RuntimeError(f"Local RDKit is missing required descriptors: {missing[:30]}")

    records = []
    seen = set()
    for raw in smiles_list:
        smi = canonicalize_smiles(raw) if canonical else (str(raw).strip() if raw is not None else None)
        if not smi:
            continue
        if deduplicate and smi in seen:
            continue
        seen.add(smi)

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue

        rec = {}
        for name in feature_cols:
            try:
                rec[name] = _safe_descriptor_value(fmap[name](mol))
            except Exception:
                rec[name] = np.nan

        sascore, molwt = _calculate_sascore_and_molwt(mol)
        rec = {"SMILES": smi, "valid": True, **rec, "SAScore": sascore, "MolWt": molwt}
        records.append(rec)

    if not records:
        return pd.DataFrame(columns=["SMILES", "valid", *feature_cols, "SAScore", "MolWt"]), feature_cols

    feats_df = pd.DataFrame(records)
    numeric_cols = [c for c in feats_df.columns if c not in {"SMILES", "valid"}]
    feats_df[numeric_cols] = feats_df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    return feats_df, feature_cols
