"""Transparent decision and uncertainty diagnostics derived from observed output.

No arbitrary AD pass/fail or calibrated prediction intervals are fabricated.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def pareto_flag(df, main='Dv_lcb',aux='Tdec_lcb'):
    """True for non-dominated rows among the supplied feasible records; ties coexist."""
    if df.empty:return pd.Series(dtype=bool,index=df.index)
    xy=df[[main,aux]].apply(pd.to_numeric,errors='coerce').to_numpy(float)
    valid=np.isfinite(xy).all(axis=1)
    result=np.zeros(len(df),dtype=bool)
    # Efficient 2D sweep for maximizing both properties.
    order=sorted(np.flatnonzero(valid),key=lambda i:(-xy[i,0],-xy[i,1]))
    best_y=-np.inf
    pos=0
    while pos<len(order):
        end=pos+1
        while end<len(order) and xy[order[end],0]==xy[order[pos],0]:end+=1
        for k in range(pos,end):
            i=order[k]
            x,y=xy[i]
            # strict dominance by a higher-x point, or same-x higher-y point
            earlier_same_x_max=xy[order[pos],1]
            result[i]=(y>best_y and y>=earlier_same_x_max)
        best_y=max(best_y,float(xy[order[pos],1]))
        pos=end
    return pd.Series(result,index=df.index)


def constraint_audit(df,cfg):
    df=df.copy()
    tests=[('Dv_pred',cfg.dv_min,'>', 'Dv_min'),('Tdec_pred',cfg.tdec_min,'>', 'Tdec_min'),
           ('Dv_pred',cfg.dv_max,'<', 'Dv_max'),('Tdec_pred',cfg.tdec_max,'<', 'Tdec_max'),
           ('SAScore',cfg.sascore_max,'<', 'SAScore_max')]
    passes=pd.Series(True,index=df.index)
    labels=[]
    for col,limit,op,name in tests:
        if limit is None:continue
        values=pd.to_numeric(df[col],errors='coerce') if col in df else pd.Series(np.nan,index=df.index)
        ok=(values>float(limit)) if op=='>' else (values<float(limit))
        ok=ok.fillna(False)
        df['constraint_'+name+'_pass']=ok
        df['constraint_'+name+'_limit']=float(limit)
        df['constraint_'+name+'_operator']=op
        passes &= ok
        labels.append((name,float(limit),op))
    df['constraints_pass']=passes
    df.attrs['constraints']=labels
    return df


def reliability_columns(df,cfg,reference_csv:Path|None=None):
    out=df.copy()
    k=1.64  # Diagnostic only. NOT a calibrated 95% bound.
    for prop,thr in [('Dv',cfg.dv_min),('Tdec',cfg.tdec_min)]:
        mu=pd.to_numeric(out.get(prop+'_pred',pd.Series(np.nan,index=out.index)),errors='coerce')
        std=pd.to_numeric(out.get(prop+'_std',pd.Series(np.nan,index=out.index)),errors='coerce')
        out[prop+'_spread']=std
        out[prop+'_gaussian_equiv_lower']=mu-k*std
        out[prop+'_gaussian_equiv_upper']=mu+k*std
        out[prop+'_point_pass']=mu>float(thr) if thr is not None else pd.Series(pd.NA,index=out.index)
        out[prop+'_spread_supported']=((mu-k*std)>float(thr)).where(std.notna()) if thr is not None else pd.Series(pd.NA,index=out.index)
    out['prediction_interval_status']='Gaussian-equivalent heuristic, uncalibrated; NOT conformal coverage'
    out['ad_status']='NOT_EVALUATED_NO_REFERENCE'
    out['ad_nearest_tanimoto']=np.nan
    if reference_csv and Path(reference_csv).is_file() and len(out):
        try:
            from rdkit import Chem,DataStructs
            from rdkit.Chem import AllChem
            refs=pd.read_csv(reference_csv)
            col=next((c for c in ('canonical_smiles','SMILES','smiles') if c in refs),None)
            if col is None: raise ValueError('AD reference needs SMILES column')
            fp=[]
            for s in refs[col].dropna().astype(str).unique():
                mol=Chem.MolFromSmiles(s)
                if mol is not None:fp.append(AllChem.GetMorganGenerator(radius=2,fpSize=2048).GetFingerprint(mol))
            if not fp: raise ValueError('No valid reference structures')
            gen=AllChem.GetMorganGenerator(radius=2,fpSize=2048)
            sims=[]
            for s in out['canonical_smiles'].astype(str):
                mol=Chem.MolFromSmiles(s)
                sims.append(max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(mol),fp)) if mol is not None else np.nan)
            out['ad_nearest_tanimoto']=sims
            out['ad_status']='SIMILARITY_ONLY_NO_VALIDATED_THRESHOLD'
        except Exception as exc:
            out['ad_status']='UNAVAILABLE_'+type(exc).__name__
    return out


def save_weight_analysis(full_ranked:pd.DataFrame, folder:Path, *, n_scan=51, top_k=50):
    """Recompute actual CAPR rank orders at all weights; export auditable Top-k."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    full_ranked.to_csv(folder/'candidate_decision_audit.csv',index=False,encoding='utf-8-sig')
    if full_ranked.empty:return
    from src.capr.capr_engine import _ranks_from_score
    w_array=np.linspace(0,1,max(11,int(n_scan)))
    tops=[];scan=[]
    k=min(max(1,int(top_k)),len(full_ranked))
    for w in w_array:
        score=w*full_ranked['z_main'].to_numpy(float)+(1-w)*full_ranked['z_aux'].to_numpy(float)
        _,order=_ranks_from_score(full_ranked,score)
        top=full_ranked.iloc[order[:k]]
        scan.append({'w_Dv':round(float(w),8),'top_k':k,'top1_smiles':str(top.iloc[0]['canonical_smiles']),
                     'topk_mean_Dv':float(pd.to_numeric(top['Dv_pred'],errors='coerce').mean()),
                     'topk_mean_Tdec':float(pd.to_numeric(top['Tdec_pred'],errors='coerce').mean())})
        for place,i in enumerate(order[:k],1):
            tops.append({'w_Dv':round(float(w),8),'rank':place,'canonical_smiles':str(full_ranked.iloc[i]['canonical_smiles'])})
    pd.DataFrame(scan).to_csv(folder/'weight_scan.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(tops).to_csv(folder/'topk_members_by_weight.csv',index=False,encoding='utf-8-sig')
    cols=['canonical_smiles','dominant_interval_start','dominant_interval_end','dominant_interval_width',
          'representative_weight','best_weight','best_rank','topk_frequency','capr_label']
    full_ranked[[c for c in cols if c in full_ranked]].to_csv(folder/'stable_intervals.csv',index=False,encoding='utf-8-sig')
