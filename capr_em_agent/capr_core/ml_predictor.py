"""Property prediction interface for the autonomous agent.

A single thin wrapper around the strict TabPFN deployment adapter located in
the generation engine. The adapter verifies the RDKit version, descriptor
schema and bundle format before any inference. Invalid input SMILES are kept as
rows with non-finite values so that callers can distinguish parse failures from
valid predictions; no values are fabricated.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

from capr_core.paths import GENERATION_SUITE, PROPERTY_MODELS_DIR

if str(GENERATION_SUITE) not in sys.path:
    sys.path.insert(0, str(GENERATION_SUITE))

_OUTPUT_COLUMNS = ["SMILES", "Dv", "Tdec", "SAScore", "MolWt"]


class MLPredictor:
    """Predict detonation velocity, decomposition temperature and SAScore."""

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        strict_schema: bool = True,
    ) -> None:
        from src.properties.predictor import PropertyPredictor

        self.models_dir = Path(models_dir) if models_dir else PROPERTY_MODELS_DIR
        self.strict_schema = bool(strict_schema)
        self.backend = PropertyPredictor(self.models_dir)

    def is_ready(self) -> bool:
        return True

    def model_summary(self) -> dict:
        return {
            "ready": True,
            "predictor": "TabPFN_RDKit2D_full_data_deployment",
            "model_directory": str(self.models_dir),
            "strict_rdkit_check": True,
            "targets": ["Dv", "Tdec"],
        }

    def predict(self, smiles_list: List[str]) -> pd.DataFrame:
        if not smiles_list:
            return pd.DataFrame(columns=_OUTPUT_COLUMNS)

        from rdkit import Chem
        from rdkit.Chem import Descriptors

        raw = pd.DataFrame({"SMILES": [str(s) for s in smiles_list]})
        predicted = self.backend.predict(raw)

        # Re-join onto the original input order so invalid SMILES are retained
        # as non-finite rows rather than silently dropped.
        predicted = predicted.set_index("SMILES")
        rows = []
        for smi in raw["SMILES"]:
            mol = Chem.MolFromSmiles(smi)
            canonical = Chem.MolToSmiles(mol) if mol is not None else None
            if canonical is not None and canonical in predicted.index:
                record = predicted.loc[canonical]
                if isinstance(record, pd.DataFrame):  # duplicate canonical rows
                    record = record.iloc[0]
                rows.append(
                    {
                        "SMILES": canonical,
                        "Dv": pd.to_numeric(record.get("Dv_pred"), errors="coerce"),
                        "Tdec": pd.to_numeric(record.get("Tdec_pred"), errors="coerce"),
                        "SAScore": pd.to_numeric(record.get("SAScore"), errors="coerce"),
                        "MolWt": float(Descriptors.MolWt(mol)),
                    }
                )
            else:
                rows.append(
                    {
                        "SMILES": smi,
                        "Dv": float("nan"),
                        "Tdec": float("nan"),
                        "SAScore": float("nan"),
                        "MolWt": float(Descriptors.MolWt(mol)) if mol is not None else float("nan"),
                    }
                )
        return pd.DataFrame(rows, columns=_OUTPUT_COLUMNS).reset_index(drop=True)


def predict_properties(
    smiles_list: List[str],
    models_dir: Optional[Path] = None,
    strict_schema: bool = True,
) -> pd.DataFrame:
    """Module-level convenience helper using the deployed TabPFN bundles."""
    return MLPredictor(
        models_dir=models_dir, strict_schema=strict_schema
    ).predict(smiles_list)
