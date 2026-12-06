#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/property_model"
export TABPFN_DEVICE="${TABPFN_DEVICE:-cuda}"
python src/make_splits.py
python src/run_validation.py --targets Td Dv
python src/export_generator_models.py --targets Td Dv --output-dir ../models/property_models
cd "$ROOT"
python - <<'PY'
import pandas as pd
from src.properties.predictor import predict_properties
x=predict_properties(pd.DataFrame({'SMILES':['CCO','c1ccccc1']}),models_dir='models/property_models')
print(x[['canonical_smiles','Dv_pred','Tdec_pred','Dv_std','Tdec_std']].to_string(index=False))
PY
