from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

CASE_CONFIGS = {
    "case1": {
        "id": "case1",
        "title": "Case 1 | NO₂ energetic molecules",
        "subtitle": "IS/Tdec-constrained Dv–SAScore CAPR reproduction",
        "description": "Reproduces the NO₂ energetic-molecule analysis with impact sensitivity and decomposition-temperature constraints.",
        "data_path": DATA_DIR / "case1" / "case1.csv",
        "name_col": "NAME",
        "smiles_col": "SMILES",
        "constraints": [
            {"column": "IS", "op": ">=", "threshold": 4.0, "label": "IS ≥ 4 J", "direction": "max"},
            {"column": "Tdec", "op": ">=", "threshold": 212.0, "label": "Tdec ≥ 212 °C", "direction": "max"},
        ],
        "main_objective": {"column": "Dv", "direction": "max", "label": "Dᵥ", "unit": "m s⁻¹"},
        "aux_objective": {"column": "SAScore", "direction": "min", "label": "SAScore", "unit": ""},
        "preference_labels": {
            "low": "SAScore_preferred",
            "middle": "balance",
            "high": "Dv_preferred",
        },
        "preference_display": {
            "SAScore_preferred": "SAScore preferred",
            "balance": "Balanced",
            "Dv_preferred": "Dᵥ preferred",
        },
        "n_scan": 501,
        "w_low": 0.33,
        "w_high": 0.67,
        "figure_layout": "3x3-like",
    },
    "case2": {
        "id": "case2",
        "title": "Case 2 | TATB crystal dataset",
        "subtitle": "MPS/SI-constrained density–SAScore CAPR reproduction",
        "description": "Reproduces the CHON organic-crystal analysis with structural constraints and density-oriented preference ranking.",
        "data_path": DATA_DIR / "case2" / "case2.csv",
        "name_col": "NAME",
        "smiles_col": "SMILES",
        "constraints": [
            {"column": "MPS", "op": ">=", "threshold": 1.8, "label": "MPS ≥ 1.8 Å", "direction": "max"},
            {"column": "SI", "op": "<=", "threshold": 0.002, "label": "SI ≤ 0.002", "direction": "min"},
        ],
        "main_objective": {"column": "density", "direction": "max", "label": "Density, ρ", "unit": "g cm⁻³"},
        "aux_objective": {"column": "SAScore", "direction": "min", "label": "SAScore", "unit": ""},
        "preference_labels": {
            "low": "SAScore_preferred",
            "middle": "balance",
            "high": "density_preferred",
        },
        "preference_display": {
            "SAScore_preferred": "SAScore preferred",
            "balance": "Balanced",
            "density_preferred": "Density preferred",
        },
        "n_scan": 501,
        "w_low": 0.33,
        "w_high": 0.67,
        "figure_layout": "2x3-like",
    },
    "case3": {
        "id": "case3",
        "title": "Case 3 | BDE–Q–SAScore dataset",
        "subtitle": "BDE-constrained Q–SAScore CAPR reproduction",
        "description": "Reproduces the BDE-constrained energetic-candidate analysis, including raw-Q, CPF and CAPR comparison logic.",
        "data_path": DATA_DIR / "case3" / "case3.csv",
        "name_col": "index",
        "smiles_col": "SMILES",
        "constraints": [
            {"column": "BDE", "op": ">=", "threshold": 120.0, "label": "BDE ≥ 120 kJ mol⁻¹", "direction": "max"},
        ],
        "main_objective": {"column": "Q", "direction": "max", "label": "Q", "unit": ""},
        "aux_objective": {"column": "SAScore", "direction": "min", "label": "SAScore", "unit": ""},
        "preference_labels": {
            "low": "SAS_preferred",
            "middle": "balance",
            "high": "Q_preferred",
        },
        "preference_display": {
            "SAS_preferred": "SAS preferred",
            "balance": "Balanced",
            "Q_preferred": "Q preferred",
        },
        "n_scan": 501,
        "w_low": 0.33,
        "w_high": 0.67,
        "figure_layout": "3row-like",
    },
}
