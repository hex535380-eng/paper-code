# -*- coding: utf-8 -*-
"""
Strict RDKit2D feature schema checker for CAPR-EM-Agent.

This version is compatible with the user's locally exported ML files:
    models/descriptor_schema.json
    models/features.json
    models/best_Dv_model.pkl
    models/best_Tdec_model.pkl

Purpose
-------
Block prediction when the current RDKit environment cannot reproduce the exact
training-time RDKit2D descriptor schema. This prevents feature-order or
feature-value mismatch across RDKit versions.
"""

from __future__ import annotations

import json
import math
import hashlib
import platform
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import rdkit


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_text(text: str) -> str:
    return _sha256_text(text)


def _safe_float(x):
    try:
        x = float(x)
        if math.isfinite(x):
            return x
        return None
    except Exception:
        return None


def descriptor_name_checksum(names: Sequence[str]) -> str:
    return _sha256_text("\n".join(map(str, names)))


def load_descriptor_schema(schema_path):
    schema_path = Path(schema_path)
    if not schema_path.exists():
        raise FileNotFoundError(f"Descriptor schema not found: {schema_path}")
    with open(schema_path, "r", encoding="utf-8") as f:
        return json.load(f)


# Backward-compatible alias used by older scripts in this project.
def load_feature_schema(schema_path):
    return load_descriptor_schema(schema_path)


def current_rdkit_descriptor_names() -> List[str]:
    return [name for name, _ in Descriptors.descList]


# Backward-compatible alias used by older scripts.
def get_current_rdkit2d_descriptor_names() -> List[str]:
    return current_rdkit_descriptor_names()


def current_descriptor_func_map():
    return {name: func for name, func in Descriptors.descList}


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


def _schema_descriptor_names(schema: Dict[str, object]) -> List[str]:
    # User-exported schema key: descriptor_names
    # Earlier project schema key: feature_cols
    names = schema.get("descriptor_names") or schema.get("feature_cols") or []
    return list(names)


def calc_descriptor_values_for_smiles(smiles, descriptor_names):
    can = canonicalize_smiles(smiles)
    if can is None:
        raise ValueError(f"Invalid SMILES for schema reference: {smiles}")

    mol = Chem.MolFromSmiles(can)
    fmap = current_descriptor_func_map()

    values = []
    for name in descriptor_names:
        if name not in fmap:
            raise RuntimeError(f"Current RDKit is missing descriptor required by schema: {name}")
        try:
            v = fmap[name](mol)
        except Exception:
            v = np.nan
        if v is None or not np.isfinite(v):
            v = np.nan
        values.append(_safe_float(v))
    return can, values


def _build_reference_records(reference_smiles: Iterable[str], descriptor_names: Sequence[str]):
    ref_records = []
    for smi in reference_smiles:
        can, vals = calc_descriptor_values_for_smiles(smi, descriptor_names)
        ref_records.append({
            "input_smiles": smi,
            "canonical_smiles": can,
            "values": vals,
        })
    return ref_records


def verify_current_rdkit_schema(schema_path, strict=True, atol=1e-10):
    """
    Verify that the current RDKit environment matches the saved training schema.

    strict=True:
      - RDKit version must match
      - descriptor names and order must match
      - reference descriptor values must match

    If any mismatch exists, raise RuntimeError and stop prediction.
    """
    schema = load_descriptor_schema(schema_path)
    return verify_feature_schema(schema, strict_version=strict, atol=atol)


def verify_feature_schema(schema: Dict[str, object], strict_version: bool = True, atol: float = 1e-10):
    """
    Backward-compatible verifier. Accepts either the user-exported schema
    (`descriptor_names`) or the earlier project schema (`feature_cols`).
    """
    expected_names = _schema_descriptor_names(schema)
    current_names = current_rdkit_descriptor_names()

    errors = []
    warnings = []

    if not expected_names:
        errors.append("descriptor_schema.json contains no descriptor_names/feature_cols.")

    saved_rdkit = schema.get("rdkit_version")
    if strict_version and saved_rdkit and rdkit.__version__ != saved_rdkit:
        errors.append(
            f"RDKit version mismatch: training={saved_rdkit}, current={rdkit.__version__}"
        )
    elif saved_rdkit and rdkit.__version__ != saved_rdkit:
        warnings.append(
            f"RDKit version mismatch: training={saved_rdkit}, current={rdkit.__version__}"
        )

    if len(current_names) != len(expected_names):
        errors.append(
            f"RDKit descriptor count mismatch: training={len(expected_names)}, current={len(current_names)}"
        )

    expected_name_checksum = (
        schema.get("descriptor_name_checksum_sha256")
        or schema.get("descriptor_name_checksum")
        or descriptor_name_checksum(expected_names)
    )
    current_expected_order_checksum = descriptor_name_checksum(expected_names)
    if expected_name_checksum and current_expected_order_checksum != expected_name_checksum:
        errors.append("Descriptor checksum stored in schema does not match descriptor_names content.")

    current_full_checksum = descriptor_name_checksum(current_names)
    if current_full_checksum != expected_name_checksum:
        # This catches order/availability changes in RDKit descList.
        errors.append(
            "RDKit descriptor-name checksum mismatch. Descriptor list/order may differ from training environment."
        )

    missing = [x for x in expected_names if x not in set(current_names)]
    if missing:
        errors.append(f"Current RDKit is missing descriptors: {missing[:30]}")

    # User-exported schema stores exact reference records and checksum.
    expected_fp_checksum = schema.get("reference_fingerprint_checksum_sha256")
    if expected_fp_checksum:
        ref_smiles = [x.get("input_smiles") for x in schema.get("reference_fingerprint", [])]
        ref_smiles = [x for x in ref_smiles if x]
        try:
            ref_records = _build_reference_records(ref_smiles, expected_names)
            current_fp_str = json.dumps(ref_records, ensure_ascii=False, sort_keys=True)
            current_fp_checksum = _sha256_text(current_fp_str)
            if current_fp_checksum != expected_fp_checksum:
                errors.append(
                    "RDKit reference-fingerprint checksum mismatch. Descriptor numerical values are not identical to training environment."
                )
        except Exception as exc:
            errors.append(f"Could not verify reference descriptor fingerprint: {exc}")

    # Earlier project schema stores checksum under reference_descriptor_value_checksum_decimals10.
    # The user-exported schema is preferred, so this block is only for compatibility.

    if errors:
        raise RuntimeError(
            "\n".join([
                "[Strict RDKit2D schema check failed] Predictions are blocked to avoid feature misalignment.",
                *[f"- {e}" for e in errors],
                "Fix: run the model-training notebook in the same conda environment used by the web agent, or use the locked RDKit environment.",
            ])
        )

    return warnings if warnings else {
        "ok": True,
        "rdkit_version": rdkit.__version__,
        "n_descriptors": len(expected_names),
        "descriptor_name_checksum_sha256": current_expected_order_checksum,
    }


def make_descriptor_schema(descriptor_names: Sequence[str], reference_smiles: Sequence[str] | None = None) -> Dict[str, object]:
    """Build a user-export-style schema for local retraining utilities."""
    if reference_smiles is None:
        reference_smiles = [
            "c1ccccc1",
            "CCO",
            "O=[N+]([O-])c1ccc([N+](=O)[O-])cc1",
            "C1=CC=C(C=C1)[N+](=O)[O-]",
            "N#N",
        ]
    descriptor_names = list(descriptor_names)
    ref_records = _build_reference_records(reference_smiles, descriptor_names)
    descriptor_name_string = "\n".join(descriptor_names)
    reference_fingerprint_string = json.dumps(ref_records, ensure_ascii=False, sort_keys=True)
    return {
        "schema_name": "CAPR_EM_Agent_RDKit2D_StrictSchema",
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "rdkit_version": rdkit.__version__,
        "n_descriptors": len(descriptor_names),
        "descriptor_names": descriptor_names,
        "descriptor_name_checksum_sha256": _sha256_text(descriptor_name_string),
        "reference_smiles": list(reference_smiles),
        "reference_fingerprint": ref_records,
        "reference_fingerprint_checksum_sha256": _sha256_text(reference_fingerprint_string),
        "strict_policy": {
            "allow_missing_descriptors": False,
            "allow_descriptor_reordering": False,
            "allow_reference_fingerprint_mismatch": False,
            "allow_rdkit_version_mismatch": False,
            "on_mismatch": "raise_error_and_stop_prediction",
        },
    }


def save_feature_schema(schema_path: Path, feature_cols: Sequence[str]) -> Dict[str, object]:
    """Backward-compatible saver used by the old retraining script."""
    schema = make_descriptor_schema(feature_cols)
    schema_path = Path(schema_path)
    schema_path.parent.mkdir(parents=True, exist_ok=True)
    with open(schema_path, "w", encoding="utf-8") as f:
        json.dump(schema, f, ensure_ascii=False, indent=2)
    return schema
