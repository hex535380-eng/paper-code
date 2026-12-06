"""Export final full-data TabPFN models for CAPR generation.

Validation and deployment are deliberately separated:
- run_validation.py reports scaffold-held-out performance using dev/test splits;
- this script then fits deployment models on ALL curated labelled records,
  because the independent-test evaluation has already been completed.

The exported bundles preserve the RDKit descriptor order and fold-local-style
preprocessing fitted on the complete deployment dataset. Prediction spread is
summarised from native TabPFN q10/q90 posterior quantiles as a Gaussian-equivalent
scale, not claimed to be a calibrated standard deviation.
"""
from __future__ import annotations
import argparse, json, hashlib, platform
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import rdkit
from rdkit.Chem import Descriptors
from sklearn.pipeline import Pipeline
from config import ROOT, TARGETS, TABPFN_DEVICE, TABPFN_DEFAULT_N_EST
from features import load_target, get_feature_matrix, preprocessing_steps


def _selected_n_estimators(target: str, explicit: int | None) -> int:
    if explicit is not None:
        return int(explicit)
    p = ROOT / "tables" / f"ensemble_select_{target}.csv"
    if p.exists():
        d = pd.read_csv(p)
        if len(d) and "n_estimators" in d and "RMSE" in d:
            d = d.dropna(subset=["RMSE"]).sort_values("RMSE")
            if len(d):
                return int(d.iloc[0]["n_estimators"])
    return int(TABPFN_DEFAULT_N_EST)


def _sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def export_target(target: str, out_dir: Path, explicit_n: int | None = None, seed: int = 0):
    from tabpfn import TabPFNRegressor
    spec=TARGETS[target]
    df=load_target(target)
    X,names=get_feature_matrix(df,target)
    y=df[spec["col"]].to_numpy(dtype=float)
    if X.shape[0] != len(y) or X.shape[1] != len(names):
        raise RuntimeError(f"Feature/target shape mismatch for {target}: {X.shape}, {len(y)}")
    prep=Pipeline(preprocessing_steps())
    Xp=prep.fit_transform(X)
    n_est=_selected_n_estimators(target, explicit_n)
    model=TabPFNRegressor(n_estimators=n_est, device=TABPFN_DEVICE,
                          ignore_pretraining_limits=True, random_state=seed)
    model.fit(Xp,y)
    out_dir.mkdir(parents=True,exist_ok=True)
    fname="dv_model.joblib" if target=="Dv" else "tdec_model.joblib"
    generator_target = "Tdec" if target == "Td" else "Dv"
    bundle={
        "format":"CAPR_TABPFN_BUNDLE_V1", "target":generator_target,
        "source_target":target, "target_column":spec["col"], "target_unit":spec["unit"],
        "descriptor_names":names, "n_descriptors":len(names),
        "rdkit_version":rdkit.__version__, "n_training":int(len(df)),
        "n_estimators":n_est, "device_at_fit":TABPFN_DEVICE,
        "preprocessor":prep, "regressor":model,
        "training_smiles_sha256":hashlib.sha256("\n".join(df.SMILES.astype(str)).encode()).hexdigest(),
        "prediction_spread":"(q90-q10)/2.563103; Gaussian-equivalent scale, not calibrated SD",
    }
    path=out_dir/fname
    joblib.dump(bundle,path,compress=3)
    # Reload immediately: catches serialization failures before generation starts.
    check=joblib.load(path)
    if check.get("format") != "CAPR_TABPFN_BUNDLE_V1" or check.get("target") != generator_target:
        raise RuntimeError(f"Reload verification failed for {path}: target/format mismatch")
    # Tiny deterministic inference smoke test on up to 3 valid training rows.
    xt=check["preprocessor"].transform(X[:min(3,len(X))])
    out=check["regressor"].predict(xt,output_type="main",quantiles=[0.1,0.5,0.9])
    if not isinstance(out,dict) or "quantiles" not in out:
        raise RuntimeError("TabPFN native posterior API did not return quantiles")
    q=np.asarray(out["quantiles"])
    if not np.isfinite(q).all():
        raise RuntimeError("Non-finite posterior quantiles in deployment smoke test")
    print(f"[export] {target}: n={len(df)}, descriptors={len(names)}, n_estimators={n_est}, device={TABPFN_DEVICE}, file={path}")
    return {"target":generator_target,"source_target":target,"n_training":len(df),"n_estimators":n_est,
            "rdkit_version":rdkit.__version__,"file":fname,"sha256":_sha256(path)}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--targets",nargs="+",choices=["Td","Dv"],default=["Td","Dv"])
    ap.add_argument("--output-dir",default=str(ROOT.parent/"models"/"property_models"))
    ap.add_argument("--n-estimators",type=int,default=None,
                    help="Override validation-selected ensemble size for both targets.")
    ap.add_argument("--seed",type=int,default=0)
    a=ap.parse_args()
    out=Path(a.output_dir).resolve()
    records=[export_target(t,out,a.n_estimators,a.seed) for t in a.targets]
    desc_names=[n for n,_ in Descriptors._descList]
    if any(rec["rdkit_version"] != rdkit.__version__ for rec in records):
        raise RuntimeError("Target bundles were exported under different RDKit versions")
    schema={"schema_name":"CAPR_TabPFN_RDKit2D_V1","rdkit_version":rdkit.__version__,
            "n_descriptors":len(desc_names),"descriptor_names":desc_names,
            "python_version":platform.python_version(),"targets":records,
            "deployment_training_policy":"full curated dataset after sealed external-test evaluation"}
    (out/"descriptor_schema.json").write_text(json.dumps(schema,indent=2),encoding="utf-8")
    (out/"model_card.json").write_text(json.dumps({"models":records,"device":TABPFN_DEVICE,
        "uncertainty_note":"q10-q90 Gaussian-equivalent spread; do not call calibrated SD without calibration evidence"},indent=2),encoding="utf-8")
    print("[export] both target bundles exported and reload/inference checked.")

if __name__=="__main__": main()
