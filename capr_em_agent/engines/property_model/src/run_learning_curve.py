"""Optional scaffold-aware learning-curve analysis on development outer folds."""
import numpy as np
import pandas as pd
from config import TARGETS, SEEDS, TABPFN_DEFAULT_N_EST, TAB_DIR, OOF_DIR
from features import load_target, get_feature_matrix
from splits import load_splits
from model import build_tabpfn
from metrics import regression_metrics

FRACTIONS=[0.25,0.50,0.75,1.0]

def run_target(target):
    df=load_target(target); X,_=get_feature_matrix(df,target)
    y=df[TARGETS[target]["col"]].to_numpy(float); sp=load_splits(target)
    groups=np.asarray(sp["groups"],dtype=object)
    ep=TAB_DIR/f"ensemble_select_{target}.csv"
    best=int(pd.read_csv(ep).sort_values("RMSE").iloc[0]["n_estimators"]) if ep.exists() else TABPFN_DEFAULT_N_EST
    rows=[]
    for rep_i,rep in enumerate(sp["outer_folds"]):
        for fold_i,fold in enumerate(rep):
            tr=np.asarray(fold["train"],int); va=np.asarray(fold["val"],int)
            ug=np.unique(groups[tr])
            for frac in FRACTIONS:
                rng=np.random.default_rng(SEEDS[0]+rep_i*1000+fold_i*31+int(frac*100))
                chosen=rng.permutation(ug)
                n_group=max(1,int(np.ceil(len(chosen)*frac)))
                keep=set(chosen[:n_group].tolist())
                sub=tr[np.array([groups[j] in keep for j in tr])]
                model=build_tabpfn(n_estimators=best,random_state=SEEDS[0]+rep_i*100+fold_i)
                model.fit(X[sub],y[sub])
                pred=np.asarray(model.predict(X[va],output_type="median")).ravel()
                met=regression_metrics(y[va],pred)
                rows.append({"target":target,"repeat":rep_i,"fold":fold_i,"fraction":frac,
                             "n_train":len(sub),"n_val":len(va),**met})
                print(f"{target} repeat {rep_i+1}/{len(sp['outer_folds'])} fold {fold_i+1} fraction {frac:.0%}")
    out=pd.DataFrame(rows)
    out.to_csv(OOF_DIR/f"learning_curve_{target}.csv",index=False)
    return out

if __name__=="__main__":
    for t in ["Dv","Td"]: run_target(t)
