# -*- coding: utf-8 -*-
"""Strict inference adapter for the exported TabPFN Dv/Tdec deployment bundles."""
from __future__ import annotations
from pathlib import Path
import hashlib, json, sqlite3, threading
import numpy as np
import pandas as pd
import joblib
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors


def canonicalize_smiles(s):
    try:
        m=Chem.MolFromSmiles(str(s))
        return Chem.MolToSmiles(m,canonical=True) if m is not None else None
    except Exception:
        return None


def _desc_matrix(smiles, names):
    funcs=dict(Descriptors._descList)
    missing=[n for n in names if n not in funcs]
    if missing:
        raise RuntimeError(f"Installed RDKit is missing {len(missing)} trained descriptors: {missing[:8]}")
    rows=[]
    for s in smiles:
        m=Chem.MolFromSmiles(str(s))
        if m is None:
            raise ValueError(f"Invalid SMILES reached descriptor calculation: {s}")
        vals=[]
        for n in names:
            try:
                v=float(funcs[n](m))
                vals.append(v if np.isfinite(v) else np.nan)
            except Exception:
                vals.append(np.nan)
        rows.append(vals)
    return pd.DataFrame(rows,columns=names,dtype=float)


SASCORE_VERSION = "ertl_schuffenhauer_2009_rdkit_contrib_2013_radius2_v1"
_SA_SCORER = None

def _load_sascorer():
    global _SA_SCORER
    if _SA_SCORER is None:
        from src.properties.sa_score import sascorer
        _SA_SCORER = sascorer
    return _SA_SCORER


def _sascore(smiles):
    # Use the canonical RDKit-contrib Ertl scorer bundled with this project.
    try:
        m=Chem.MolFromSmiles(str(smiles))
        if m is None: return np.nan
        return float(_load_sascorer().calculateScore(m))
    except Exception:
        return np.nan


class PropertyPredictor:
    CACHE_DB="prediction_cache.sqlite"
    def __init__(self,models_dir="models/property_models"):
        self.models_dir=Path(models_dir)
        self.dv_path=self.models_dir/"dv_model.joblib"
        self.td_path=self.models_dir/"tdec_model.joblib"
        for p in (self.dv_path,self.td_path):
            if not p.exists():
                raise FileNotFoundError(f"Missing TabPFN deployment model: {p}. Run the property-model training/export sequence first.")
        self.dv=joblib.load(self.dv_path); self.td=joblib.load(self.td_path)
        for target,b in (("Dv",self.dv),("Tdec",self.td)):
            if b.get("format")!="CAPR_TABPFN_BUNDLE_V1" or b.get("target")!=target:
                raise RuntimeError(f"{target} model bundle format/target mismatch")
            if b.get("rdkit_version")!=rdkit.__version__:
                raise RuntimeError(f"RDKit version mismatch for {target}: trained={b.get('rdkit_version')}, current={rdkit.__version__}. Recreate the environment matching the training/export version.")
        if self.dv["descriptor_names"] != self.td["descriptor_names"]:
            raise RuntimeError("Dv and Tdec descriptor schemas differ; refusing shared prediction.")
        schema=self.models_dir/"descriptor_schema.json"
        if not schema.exists(): raise FileNotFoundError(schema)
        schema_obj=json.loads(schema.read_text(encoding="utf-8"))
        if schema_obj.get("rdkit_version") != rdkit.__version__:
            raise RuntimeError(f"Descriptor schema RDKit mismatch: schema={schema_obj.get('rdkit_version')}, current={rdkit.__version__}")
        if schema_obj.get("descriptor_names") != self.dv["descriptor_names"]:
            raise RuntimeError("Exported model descriptor order does not match descriptor_schema.json")
        self.model_key=self._make_key()
        self.conn=sqlite3.connect(str(self.models_dir/self.CACHE_DB),check_same_thread=False)
        self.conn.execute("CREATE TABLE IF NOT EXISTS pred(model_key TEXT, smiles TEXT, dv_pred REAL, tdec_pred REAL, dv_std REAL, tdec_std REAL, sascore REAL, PRIMARY KEY(model_key,smiles))")
        self.conn.commit(); self.lock=threading.Lock()

    def _make_key(self):
        h=hashlib.sha256()
        for p in (self.dv_path,self.td_path,self.models_dir/"descriptor_schema.json"):
            st=p.stat()
            h.update(f"{p.name}|{st.st_size}|{st.st_mtime_ns}".encode())
        for bundle in (self.dv,self.td):
            h.update(str(bundle.get("training_smiles_sha256","")).encode())
            h.update(str(bundle.get("n_estimators","")).encode())
            h.update(str(bundle.get("rdkit_version","")).encode())
        h.update(SASCORE_VERSION.encode())
        return h.hexdigest()

    @staticmethod
    def _posterior(bundle,X):
        Xp=bundle["preprocessor"].transform(X)
        out=bundle["regressor"].predict(Xp,output_type="main",quantiles=[0.1,0.5,0.9])
        if not isinstance(out,dict) or "quantiles" not in out:
            raise RuntimeError("TabPFN posterior API mismatch: expected output_type='main' with quantiles")
        q=np.asarray(out["quantiles"],dtype=float)
        if q.ndim!=2: raise RuntimeError(f"Unexpected TabPFN quantile shape: {q.shape}")
        if q.shape[0]==3: q=q.T
        elif q.shape[1]!=3: raise RuntimeError(f"Cannot orient TabPFN quantile array: {q.shape}")
        med=q[:,1]
        # Gaussian-equivalent spread from central 80% posterior interval.
        spread=np.maximum(q[:,2]-q[:,0],0.0)/2.5631031311
        if not np.isfinite(med).all() or not np.isfinite(spread).all():
            raise RuntimeError("Non-finite TabPFN prediction or posterior spread")
        return med,spread

    def predict(self,df):
        out=df.copy()
        col=next((c for c in ("canonical_smiles","SMILES","smiles") if c in out.columns),None)
        if col is None: raise KeyError("Input dataframe must contain canonical_smiles, SMILES or smiles")
        raw=out[col].astype(str).tolist()
        cans=[canonicalize_smiles(s) for s in raw]
        out["canonical_smiles"]=cans
        valid=[s for s in cans if s is not None]
        unique=list(dict.fromkeys(valid))
        if not unique:
            for c in ("Dv_pred","Tdec_pred","Dv_std","Tdec_std","SAScore"):
                out[c]=np.nan
            return out
        cur=self.conn.cursor(); qmarks=','.join('?' for _ in unique)
        cached={r[0]:r[1:] for r in cur.execute(f"SELECT smiles,dv_pred,tdec_pred,dv_std,tdec_std,sascore FROM pred WHERE model_key=? AND smiles IN ({qmarks})",[self.model_key]+unique).fetchall()}
        pending=[s for s in unique if s not in cached]
        if pending:
            names=self.dv["descriptor_names"]
            X=_desc_matrix(pending,names)
            dv,dvs=self._posterior(self.dv,X); td,tds=self._posterior(self.td,X)
            new=[]
            for i,s in enumerate(pending):
                new.append((self.model_key,s,float(dv[i]),float(td[i]),float(dvs[i]),float(tds[i]),float(_sascore(s))))
            with self.lock:
                self.conn.executemany("INSERT OR REPLACE INTO pred VALUES (?,?,?,?,?,?,?)",new); self.conn.commit()
            cached.update({r[1]:r[2:] for r in new})
        for c in ("Dv_pred","Tdec_pred","Dv_std","Tdec_std","SAScore"):
            out[c]=[cached[s][{"Dv_pred":0,"Tdec_pred":1,"Dv_std":2,"Tdec_std":3,"SAScore":4}[c]] if s is not None else np.nan for s in cans]
        out["property_model_mode"]="TabPFN_RDKit2D_full_data_deployment"
        out["property_model_status"]="strict_bundle_and_RDKit_version_verified; spread=(q90-q10)/2.5631"
        return out

_SINGLETONS={}
def get_predictor(models_dir="models/property_models"):
    key=str(Path(models_dir).resolve())
    if key not in _SINGLETONS: _SINGLETONS[key]=PropertyPredictor(models_dir)
    return _SINGLETONS[key]
def predict_properties(df,models_dir="models/property_models"):
    return get_predictor(models_dir).predict(df)
