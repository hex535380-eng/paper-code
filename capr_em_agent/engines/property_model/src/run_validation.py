"""Full validation: repeated scaffold-grouped OOF, sealed test, multi-level UQ."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from config import (SEEDS, TARGETS, CONFORMAL_LEVELS, N_CALIB_FOLDS, BOOTSTRAP_N,
                    Y_SCRAMBLE_N, TABPFN_N_ESTIMATORS, TABPFN_DEFAULT_N_EST,
                    OOF_DIR, TEST_DIR, UQ_DIR, OOD_DIR, TAB_DIR)
from features import load_target, get_feature_matrix, preprocessing_steps
from splits import load_splits
from model import build_tabpfn, posterior_outputs
from posterior import PosteriorResult
from metrics import regression_metrics, bootstrap_metric_ci
from conformal import cross_conformal_multi_levels
from ood import ApplicabilityDomain, novelty_uncertainty_coupling, stratified_by_novelty


def preprocess_fit_transform(X_train, X_other):
    pipe = Pipeline(preprocessing_steps())
    pipe.fit(X_train)
    return pipe.transform(X_train), pipe.transform(X_other)


def oof_evaluation(X, y, splits, n_estimators, seed, quick=False):
    """Repeated scaffold-grouped OOF. Every dev sample is predicted out-of-fold per repeat."""
    pred_sum=np.zeros(len(y),dtype=float)
    pred_sq_sum=np.zeros(len(y),dtype=float)
    pred_count=np.zeros(len(y),dtype=int)
    fold_first=np.full(len(y),-1,dtype=int)
    repeats=splits["outer_folds"][:1] if quick else splits["outer_folds"]
    for rep_i, repeat in enumerate(repeats):
        for fold_i, fold in enumerate(repeat):
            tr=np.asarray(fold["train"],dtype=int); va=np.asarray(fold["val"],dtype=int)
            model=build_tabpfn(n_estimators=n_estimators,random_state=seed+rep_i*100+fold_i)
            model.fit(X[tr],y[tr])
            pred=np.asarray(model.predict(X[va],output_type="median")).ravel()
            pred_sum[va]+=pred; pred_sq_sum[va]+=pred**2; pred_count[va]+=1
            if rep_i==0: fold_first[va]=fold_i
    mask=pred_count>0
    pred=np.full(len(y),np.nan,dtype=float)
    pred[mask]=pred_sum[mask]/pred_count[mask]
    pred_sd=np.full(len(y),np.nan,dtype=float)
    pred_sd[mask]=np.sqrt(np.maximum(pred_sq_sum[mask]/pred_count[mask]-pred[mask]**2,0.0))
    return regression_metrics(y[mask],pred[mask]),pred,pred_count,fold_first,pred_sd


def _interval_metrics(y,lo,hi,level):
    alpha=1-float(level); width=np.maximum(hi-lo,0.0)
    inside=(y>=lo)&(y<=hi)&(lo<=hi)
    score=width.copy()
    below=y<lo; above=y>hi
    score[below]+=2/alpha*(lo[below]-y[below])
    score[above]+=2/alpha*(y[above]-hi[above])
    return {"n":len(y),"PICP":float(np.mean(inside)),"MPIW":float(np.mean(width)),
            "Median_width":float(np.median(width)),"Interval_score":float(np.mean(score))}


def _bootstrap_interval(y,lo,hi,level,n_boot,seed):
    rng=np.random.default_rng(seed); n=len(y); alpha=1-float(level)
    ix=rng.integers(0,n,size=(n_boot,n))
    yy=np.asarray(y)[ix]; ll=np.asarray(lo)[ix]; hh=np.asarray(hi)[ix]
    width=np.maximum(hh-ll,0.0); inside=(yy>=ll)&(yy<=hh)&(ll<=hh)
    score=width.copy()
    below=yy<ll; above=yy>hh
    score+=(2/alpha)*np.where(below,ll-yy,0.0)
    score+=(2/alpha)*np.where(above,yy-hh,0.0)
    vals={"PICP":inside.mean(axis=1),"MPIW":width.mean(axis=1),
          "Interval_score":score.mean(axis=1)}
    return {f"{k}_CI_low":float(np.quantile(v,.025)) for k,v in vals.items()} | {
            f"{k}_CI_high":float(np.quantile(v,.975)) for k,v in vals.items()}


def validate_target(target,quick=False):
    spec=TARGETS[target]; col=spec["col"]
    df=load_target(target); X,names=get_feature_matrix(df,target)
    y=df[col].to_numpy(float); splits=load_splits(target)
    dev=np.asarray(splits["dev_idx"],int); test=np.asarray(splits["test_idx"],int)
    groups=splits["groups"]; groups_dev=[groups[i] for i in dev]
    levels=CONFORMAL_LEVELS

    # Model selection on repeated development OOF; retain the selected OOF predictions.
    est_grid=[TABPFN_DEFAULT_N_EST] if quick else TABPFN_N_ESTIMATORS
    est_results={}; oof_cache={}
    for ne in est_grid:
        met,pred,count,fold,pred_sd=oof_evaluation(X,y,splits,ne,SEEDS[0],quick=quick)
        est_results[ne]=met; oof_cache[ne]=(pred,count,fold,pred_sd)
        print(f"[{target}] ensemble={ne}: repeated OOF R2={met['R2']:.4f}, MAE={met['MAE']:.3f}")
    best_ne=min(est_results,key=lambda k:est_results[k]["RMSE"])
    pd.DataFrame([{"n_estimators":k,**v} for k,v in est_results.items()]).to_csv(
        TAB_DIR/f"ensemble_select_{target}.csv",index=False,encoding="utf-8-sig")

    oof_pred,oof_count,oof_fold,oof_sd=oof_cache[best_ne]
    oof_mask=np.isfinite(oof_pred)&(oof_count>0)
    oof_df=pd.DataFrame({"idx":np.where(oof_mask)[0],"y":y[oof_mask],"pred":oof_pred[oof_mask],
                         "fold":oof_fold[oof_mask],"repeat_count":oof_count[oof_mask],
                         "SMILES":df.loc[oof_mask,"SMILES"].to_numpy(),
                         "scaffold":np.asarray(groups,dtype=object)[oof_mask]})
    oof_df.to_csv(OOF_DIR/f"oof_predictions_{target}.csv",index=False,encoding="utf-8-sig")

    # Fit selected model on all development data; external test remains sealed until final evaluation.
    final=build_tabpfn(n_estimators=best_ne,random_state=SEEDS[0])
    final.fit(X[dev],y[dev])
    post=PosteriorResult.from_outputs(posterior_outputs(final,X[test]))
    test_met=regression_metrics(y[test],post.point)
    ci={m:bootstrap_metric_ci(y[test],post.point,
          lambda a,b:regression_metrics(a,b)[m],
          n_boot=200 if quick else BOOTSTRAP_N,seed=SEEDS[0]) for m in ["R2","MAE","RMSE"]}
    pd.DataFrame([{"target":target,"n_estimators":best_ne,**test_met,
                   **{f"{k}_ci":v for k,v in ci.items()}}]).to_csv(
        TAB_DIR/f"external_test_{target}.csv",index=False,encoding="utf-8-sig")

    test_df=pd.DataFrame({"idx":test,"y":y[test],"pred":post.point,
                          "native_width90":post.interval_width(.90),
                          "SMILES":df.loc[test,"SMILES"].to_numpy(),
                          "scaffold":np.asarray(groups,dtype=object)[test]})
    test_df.to_csv(TEST_DIR/f"test_predictions_{target}.csv",index=False,encoding="utf-8-sig")
    test_df[["idx","SMILES","scaffold","y"]].to_csv(
        TEST_DIR/f"test_metadata_{target}.csv",index=False,encoding="utf-8-sig")

    # Multi-level cross-conformal intervals; fold models are fitted once per method family.
    k_cal=2 if quick else N_CALIB_FOLDS
    interval_local=cross_conformal_multi_levels(
        X[dev],y[dev],groups_dev,X[test],target,levels,best_ne,k=k_cal,seed=SEEDS[0])
    interval_local["idx"]=test[interval_local["test_row"].to_numpy(int)]
    interval_local["y"]=y[test[interval_local["test_row"].to_numpy(int)]]
    interval_local["SMILES"]=df.loc[test[interval_local["test_row"].to_numpy(int)],"SMILES"].to_numpy()
    interval_local["scaffold"]=np.asarray(groups,dtype=object)[test[interval_local["test_row"].to_numpy(int)]]
    interval_local["method_label"]=interval_local["method"].map({
        "cross_cqr":"Cross-CQR-style","symmetric":"Symmetric-score","native":"Native posterior"})
    interval_local.to_csv(UQ_DIR/f"interval_predictions_{target}.csv",index=False,encoding="utf-8-sig")

    # Aggregate interval metrics + bootstrap CI; save coverage summary compatible with old project.
    uq_rows=[]; boot_rows=[]
    for (level,method),g in interval_local.groupby(["level","method"]):
        g=g.sort_values("idx")
        m=_interval_metrics(g.y.to_numpy(),g.lower.to_numpy(),g.upper.to_numpy(),level)
        ci_int=_bootstrap_interval(g.y.to_numpy(),g.lower.to_numpy(),g.upper.to_numpy(),
                                   level,200 if quick else BOOTSTRAP_N,SEEDS[0]+int(level*1000))
        uq_rows.append({"level":level,"method":method,**m,**ci_int})
        boot_rows.append({"target":target,"level":level,"method":method,**ci_int})
    pd.DataFrame(uq_rows).to_csv(TAB_DIR/f"conformal_coverage_{target}.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(boot_rows).to_csv(UQ_DIR/f"bootstrap_interval_metrics_{target}.csv",index=False,encoding="utf-8-sig")

    cal_rows=[]
    for method,g in interval_local.groupby("method"):
        diffs=[]
        for level,d in g.groupby("level"):
            picp=float(np.mean((d.y>=d.lower)&(d.y<=d.upper)))
            diffs.append(abs(picp-float(level)))
            cal_rows.append({"target":target,"method":method,"level":level,
                             "PICP":picp,"coverage_error":picp-float(level),"n":len(d)})
        cal_rows.append({"target":target,"method":method,"level":"ALL",
                         "ACE":float(np.mean(diffs)),"MaxCE":float(np.max(diffs)),"n_levels":len(diffs)})
    pd.DataFrame(cal_rows).to_csv(UQ_DIR/f"calibration_summary_{target}.csv",index=False,encoding="utf-8-sig")

    # OOD/applicability diagnostics, retaining the 90% Cross-CQR interval.
    Xdev_proc,Xtest_proc=preprocess_fit_transform(X[dev],X[test])
    ad=ApplicabilityDomain.fit(Xdev_proc); sc=ad.score(Xtest_proc)
    abs_err=np.abs(y[test]-post.point)
    coupling=novelty_uncertainty_coupling(sc["nn_distance"],post.interval_width(.90),abs_err)
    cqr90=interval_local[(interval_local.method=="cross_cqr")&(interval_local.level==.90)].sort_values("idx")
    strat=stratified_by_novelty(sc["nn_distance"],post.interval_width(.90),abs_err,
                                cqr90.lower.to_numpy(),cqr90.upper.to_numpy(),y[test])
    with open(OOD_DIR/f"ood_{target}.json","w") as f:
        json.dump({"hat_threshold":ad.hat_threshold,"outside_hat":int(sc["outside_hat"].sum()),
                   "coupling":coupling,"stratified":strat},f,indent=2)
    pd.DataFrame({"idx":test,"leverage":sc["leverage"],"nn_distance":sc["nn_distance"],
                  "mahalanobis":sc["mahalanobis"],"width90":post.interval_width(.90),
                  "abs_error":abs_err,"scaffold":np.asarray(groups,dtype=object)[test]}).to_csv(
        OOD_DIR/f"ood_scores_{target}.csv",index=False,encoding="utf-8-sig")

    # Y-scrambling control
    n_scr=10 if quick else Y_SCRAMBLE_N
    rng=np.random.default_rng(SEEDS[0]); scr_r2=[]
    for _ in range(n_scr):
        yp=rng.permutation(y[dev])
        m=build_tabpfn(n_estimators=best_ne,random_state=SEEDS[0]); m.fit(X[dev],yp)
        pred=np.asarray(m.predict(X[test],output_type="median")).ravel()
        scr_r2.append(regression_metrics(y[test],pred)["R2"])
    with open(TEST_DIR/f"y_scramble_{target}.json","w") as f:
        json.dump({"scrambled_R2_mean":float(np.mean(scr_r2)),"scrambled_R2_max":float(np.max(scr_r2)),
                   "real_R2":test_met["R2"]},f,indent=2)
    return {"target":target,"best_n_estimators":best_ne,"oof":regression_metrics(y[oof_mask],oof_pred[oof_mask]),
            "external":test_met,"ci":ci,"coupling":coupling,"scrambled_R2":float(np.mean(scr_r2))}


def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--targets",nargs="+",default=["Td","Dv"])
    ap.add_argument("--quick",action="store_true")
    a=ap.parse_args()
    summary=[validate_target(t,quick=a.quick) for t in a.targets]
    with open(TEST_DIR/"validation_summary.json","w") as f: json.dump(summary,f,indent=2)
    print(json.dumps(summary,indent=2))


if __name__=="__main__": main()
