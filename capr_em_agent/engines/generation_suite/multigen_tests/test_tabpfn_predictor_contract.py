import json
import joblib
import numpy as np
import pandas as pd
import rdkit
from pathlib import Path

from src.properties.predictor import PropertyPredictor


class IdentityPreprocessor:
    def transform(self, X):
        return np.asarray(X, dtype=float)


class FakeTabPFNRegressor:
    def predict(self, X, output_type="main", quantiles=None):
        n = len(X)
        center = np.full(n, 123.0)
        return {"quantiles": np.vstack([center - 10, center, center + 10])}


def test_exported_tabpfn_bundle_contract(tmp_path):
    names = ["MolWt"]
    for target, filename in [("Dv", "dv_model.joblib"), ("Tdec", "tdec_model.joblib")]:
        bundle = {
            "format": "CAPR_TABPFN_BUNDLE_V1", "target": target,
            "descriptor_names": names, "rdkit_version": rdkit.__version__,
            "preprocessor": IdentityPreprocessor(), "regressor": FakeTabPFNRegressor(),
            "training_smiles_sha256": "test", "n_estimators": 4,
        }
        joblib.dump(bundle, tmp_path / filename)
    (tmp_path / "descriptor_schema.json").write_text(json.dumps({
        "rdkit_version": rdkit.__version__, "descriptor_names": names
    }))
    predictor = PropertyPredictor(tmp_path)
    try:
        result = predictor.predict(pd.DataFrame({"SMILES": ["CCO", "CCO", "not_a_smiles"]}))
        assert result.loc[0, "Dv_pred"] == 123.0
        assert result.loc[0, "Tdec_pred"] == 123.0
        assert np.isclose(result.loc[0, "Dv_std"], 20 / 2.5631031311)
        assert result.loc[0, "canonical_smiles"] == result.loc[1, "canonical_smiles"]
        assert pd.isna(result.loc[2, "Dv_pred"])
    finally:
        predictor.conn.close()
