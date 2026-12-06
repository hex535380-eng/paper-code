"""Property prediction tool."""
from __future__ import annotations

from typing import Any, Dict

from capr.molecules import resolve_molecule_name
from capr_core.ml_predictor import MLPredictor


def predict(smiles: str = "", name: str = "") -> Dict[str, Any]:
    """Predict detonation velocity, decomposition temperature and SAScore."""
    target = smiles or resolve_molecule_name(name or "")
    if not target:
        return {
            "resolved": False,
            "message": "No known molecule matched. Request a SMILES from the user.",
        }

    predictor = MLPredictor(strict_schema=False)
    df = predictor.predict([target])
    if df.empty:
        return {"resolved": False, "message": f"Invalid SMILES: {target}"}

    row = df.iloc[0].to_dict()
    cleaned: Dict[str, Any] = {"resolved": True}
    for key, value in row.items():
        try:
            cleaned[key] = float(value) if value == value else None
        except (TypeError, ValueError):
            cleaned[key] = value
    return cleaned


PREDICT_PARAMETERS: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "smiles": {"type": "string", "description": "SMILES string of the molecule"},
        "name": {
            "type": "string",
            "description": "Common name or abbreviation, e.g. TNT, RDX, HMX, CL-20",
        },
    },
}


def register(registry: Any) -> None:
    registry.register(
        name="predict_properties",
        description=(
            "Predict detonation velocity Dv, thermal decomposition temperature "
            "Tdec, SAScore and molecular weight for a SMILES or known molecule."
        ),
        parameters=PREDICT_PARAMETERS,
        function=predict,
    )
