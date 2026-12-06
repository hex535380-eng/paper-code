"""Runtime diagnostics for the exported TabPFN deployment bundles."""
from __future__ import annotations
from pathlib import Path
from datetime import datetime
import json, traceback
import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors


def _record(check,status,message,details=None):
    return {"check":check,"status":status,"message":message,"details":details or {}}
def _status(records):
    return "fail" if any(r["status"]=="fail" for r in records) else ("warn" if any(r["status"]=="warn" for r in records) else "pass")

def diagnose_input_feature_matrix(smiles,models_dir,label="prediction_input"):
    records=[]; raw=list(smiles or []); names=[]
    try:
        schema=json.loads((Path(models_dir)/"descriptor_schema.json").read_text(encoding="utf-8"))
        names=schema["descriptor_names"]
        valid=[]
        for s in raw:
            m=Chem.MolFromSmiles(str(s)) if s else None
            if m is not None: valid.append(m)
        records.append(_record("input_smiles_validity","pass" if len(valid)>0 or len(raw)==0 else "warn",f"Valid SMILES: {len(valid)}/{len(raw)}"))
        records.append(_record("descriptor_schema","pass","Descriptor schema loaded",{"n_descriptors":len(names)}))
    except Exception as e:
        records.append(_record("input_feature_matrix","fail",str(e),{"traceback":traceback.format_exc()}))
    return {"label":label,"n_input_rows":len(raw),"n_valid_smiles":len(valid) if 'valid' in locals() else 0,
            "feature_shape":[len(valid),len(names)],"records":records,"status":_status(records)}

def run_property_model_diagnostics(models_dir,smoke_smiles=None):
    md=Path(models_dir); records=[]; sections={}
    required=["dv_model.joblib","tdec_model.joblib","descriptor_schema.json","model_card.json"]
    for f in required:
        p=md/f; records.append(_record(f,"pass" if p.exists() else "fail",f"{'Found' if p.exists() else 'Missing'} {p}"))
    sections["required_files"]={"records":records,"status":_status(records)}
    try:
        from src.properties.predictor import predict_properties
        test=smoke_smiles or ["c1ccccc1","CCO","O=[N+]([O-])c1ccc([N+](=O)[O-])cc1"]
        pred=predict_properties(pd.DataFrame({"SMILES":test}),models_dir=md)
        ok=bool(len(pred) and pred[["Dv_pred","Tdec_pred"]].notna().all().all())
        sections["smoke_prediction"]={"records":[_record("smoke_prediction","pass" if ok else "fail",f"TabPFN smoke prediction rows={len(pred)}")],"status":"pass" if ok else "fail","preview":pred.head(5).to_dict("records")}
    except Exception as e:
        sections["smoke_prediction"]={"records":[_record("smoke_prediction","fail",str(e),{"traceback":traceback.format_exc()})],"status":"fail"}
    statuses=[x["status"] for x in sections.values()]
    overall="fail" if "fail" in statuses else ("warn" if "warn" in statuses else "pass")
    return {"created_at":datetime.now().isoformat(),"models_dir":str(md),"sections":sections,
            "overall_status":overall,"blocking":overall=="fail",
            "summary":{"n_pass":sum(r["status"]=="pass" for x in sections.values() for r in x["records"]),
                       "n_fail":sum(r["status"]=="fail" for x in sections.values() for r in x["records"]),
                       "n_warn":sum(r["status"]=="warn" for x in sections.values() for r in x["records"])}}

def save_diagnostics_report(diag,out,prefix="property_model_preflight"):
    p=Path(out)/f"{prefix}.json"; p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(diag,indent=2,ensure_ascii=False,default=str),encoding="utf-8"); return p

def assert_diagnostics_passed(diag):
    if diag.get("overall_status")=="fail":
        raise RuntimeError("TabPFN model preflight failed: "+str(diag.get("summary",{})))

def diagnostics_failure_message(diag):
    return str(diag)
