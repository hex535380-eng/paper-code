"""Unified molecular evaluation for Case 1: maximize Dv_pred and Tdec_pred.

Dv/Tdec use the article-final ML models and the strict RDKit descriptor
schema (src.properties.predictor.predict_properties); no proxy is used for
them. The predictor additionally reports the standard Ertl & Schuffenhauer
SAScore (1 easy ... 10 hard), but this evaluate surfaces Dv/Tdec only.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd

from src.properties.predictor import predict_properties
from .common import canonical


def evaluate(smiles, models_dir, cache=None):
    cache = {} if cache is None else cache
    incoming = list(dict.fromkeys(s for s in (canonical(s) for s in smiles) if s))
    pending = [s for s in incoming if s not in cache]
    if pending:
        md = Path(models_dir)
        df = predict_properties(pd.DataFrame({'canonical_smiles': pending}), models_dir=str(md))
        for _, r in df.iterrows():
            key = r['canonical_smiles']
            dv = float(r['Dv_pred']); td = float(r['Tdec_pred'])
            if not (np.isfinite(dv) and np.isfinite(td)):
                raise RuntimeError('Non-finite Dv/Tdec prediction for ' + str(key))
            cache[key] = {'Dv_pred': dv, 'Tdec_pred': td}
    return pd.DataFrame([{'canonical_smiles': s, **cache[s]} for s in incoming])


def feasible(df, min_dv=None, min_tdec=None):
    out = df.copy()
    mask = pd.Series(True, index=out.index)
    if min_dv is not None:
        mask &= pd.to_numeric(out['Dv_pred'], errors='coerce') > float(min_dv)
    if min_tdec is not None:
        mask &= pd.to_numeric(out['Tdec_pred'], errors='coerce') > float(min_tdec)
    return out.loc[mask].copy()
