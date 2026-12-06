"""CAPR quick design: saved generator -> batch sampling -> TabPFN -> feasible -> CAPR.
No generator fine-tuning or feedback happens here. `max_rounds` means batch budget.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import numpy as np

from .finetuned_generators import SavedGenerator, current_corpus


def _meets_constraints(df,cfg):
    if df.empty: return pd.Series(False,index=df.index)
    mask=pd.Series(True,index=df.index)
    # Strict inequalities mirror the user task: Dv > 8500, SAScore < 7.0.
    for name,limit,op in [('Dv_pred',cfg.dv_min,'gt'),('Tdec_pred',cfg.tdec_min,'gt'),
                          ('Dv_pred',cfg.dv_max,'lt'),('Tdec_pred',cfg.tdec_max,'lt'),
                          ('SAScore',cfg.sascore_max,'lt')]:
        if limit is not None:
            values=pd.to_numeric(df[name],errors='coerce')
            mask &= values.gt(float(limit)) if op=='gt' else values.lt(float(limit))
    mask &= np.isfinite(pd.to_numeric(df['Dv_pred'],errors='coerce'))
    mask &= np.isfinite(pd.to_numeric(df['Tdec_pred'],errors='coerce'))
    mask &= np.isfinite(pd.to_numeric(df['SAScore'],errors='coerce'))
    return mask.fillna(False)


def _rank(feasible,cfg,diagnostics_dir=None):
    from multigen.capr_al import add_lcb_columns
    from src.capr.capr_engine import capr_rank
    if feasible.empty: return pd.DataFrame(columns=['SMILES','Dv','Tdec','SAScore','is_feasible','capr_score','CAPR'])
    tmp=add_lcb_columns(feasible.copy())
    preference={'Dv_preferred':'Dv','Balanced':'Balanced','Tdec_preferred':'Tdec'}[cfg.preference_mode]
    r=capr_rank(tmp,main='Dv_lcb',aux='Tdec_lcb',preference=preference,
                n_scan=int(cfg.n_scan_points),w_low=float(cfg.w_low),w_high=float(cfg.w_high),
                top_k=min(int(cfg.required_n),len(tmp)))
    # Keep the full feasible pool for diagnostics; Top-k truncation happens after
    # CPF, weight scans and audit artifacts are calculated.
    from .decision_inspection import pareto_flag, constraint_audit, reliability_columns, save_weight_analysis
    r['is_constrained_pareto']=pareto_flag(r,'Dv_lcb','Tdec_lcb')
    r=constraint_audit(r,cfg)
    ref=Path(__file__).resolve().parents[1]/'models'/'property_models'/'reference_training_smiles.csv'
    r=reliability_columns(r,cfg,ref)
    if diagnostics_dir is not None:
        save_weight_analysis(r,diagnostics_dir,n_scan=cfg.n_scan_points,top_k=cfg.required_n)
    r=r.head(int(cfg.required_n)).copy()
    r['SMILES']=r['canonical_smiles']
    r['Dv']=r['Dv_pred']; r['Tdec']=r['Tdec_pred']
    r['is_feasible']=True
    r['CAPR']=r['capr_score']
    r['z_Dv']=r['z_main'];r['z_Tdec']=r['z_aux']
    return r.reset_index(drop=True)


def run_fast(cfg, output_dir, models_dir, sampler=None, predict_fn=None,
             journal=None, resume=False, llm_rounds=False, allow_batch_adjust=False):
    """Fast mode; sampler/predict_fn injections permit integration tests without GPU."""
    from multigen.common import canonical_nostereo
    from multigen.capr_al import predict_candidates
    from .finetuned_generators import corpus_hash
    kind=cfg.generation_method
    sampler=sampler if sampler is not None else SavedGenerator(kind,seed=cfg.rnn_seed or 42)
    predict_fn=predict_fn if predict_fn is not None else predict_candidates
    batch=int(cfg.batch_size) if cfg.batch_size and cfg.batch_size>0 else 500
    max_batches=int(cfg.max_rounds)
    if batch<1 or max_batches<1: raise ValueError('batch_size and max_rounds must be positive')
    max_attempts=min(batch*max_batches, int(__import__('os').environ.get('CAPR_FAST_MAX_ATTEMPTS','10000')))
    initial=current_corpus()
    seen=set(initial)
    feasible_parts=[]; metric_rows=[]; pred_parts=[]; total_raw=0; unique_n=0
    start_ix=1
    decisions=[]
    if journal is not None and resume:
        old=journal.load_checkpoint('fast')
        if old:
            if old.get('corpus_sha256')!=corpus_hash(initial):
                raise RuntimeError('Cannot resume: fine-tuning corpus SHA256 changed')
            if old.get('generator')!=kind or old.get('preference')!=cfg.preference_mode:
                raise RuntimeError('Cannot resume: generator or preference differs from checkpoint')
            seen=set(old['seen'])
            metric_rows=list(old['metrics']); total_raw=int(old['raw_attempts']); unique_n=int(old['unique_new_valid'])
            decisions=list(old.get('decisions',[]))
            batch=int(old.get('next_batch_size',batch))
            if hasattr(sampler,'temperature'):
                sampler.temperature=float(old.get('next_temperature',getattr(sampler,'temperature',1.0)))
            for info in metric_rows:
                path=journal.directory/f"batch_{int(info['batch']):03d}_predicted.csv"
                if path.exists():
                    pred=pd.read_csv(path)
                    pred_parts.append(pred)
                    mask=_meets_constraints(pred,cfg)
                    if mask.any():feasible_parts.append(pred.loc[mask].copy())
            start_ix=1+int(old['completed_units'])
            if hasattr(sampler,'batch_index'):sampler.batch_index=start_ix-1
            if old.get('requested')!=int(cfg.required_n):
                raise RuntimeError('Cannot resume: required_n changed')
    if journal is not None:
        journal.event('initializing',status='running',generator=kind,
                      completed_units=start_ix-1,raw_attempts=total_raw,valid_unique=unique_n,
                      feasible=sum(map(len,feasible_parts)))
    for ix in range(start_ix,max_batches+1):
        if journal is not None:journal.check_cancel()
        remaining=max_attempts-total_raw
        if remaining<=0: break
        n=min(batch,remaining)
        if journal is not None:journal.event('sampling',batch=ix,raw_attempts=total_raw)
        raw=sampler.sample(n)
        if journal is not None:journal.check_cancel()
        total_raw+=len(raw)
        cleaned=[]
        for s in raw:
            c=canonical_nostereo(s) if s else None
            if c and c not in seen:
                seen.add(c); cleaned.append(c)
        unique_n+=len(cleaned)
        if journal is not None:journal.event('predicting',batch=ix,valid_unique=unique_n)
        prediction=predict_fn(cleaned,models_dir) if cleaned else pd.DataFrame()
        if journal is not None:journal.check_cancel()
        if len(prediction):
            prediction=prediction.copy()
            prediction['batch']=ix
            pred_parts.append(prediction)
            mask=_meets_constraints(prediction,cfg)
            accepted=prediction.loc[mask].copy()
            if len(accepted): feasible_parts.append(accepted)
        n_safe=sum(map(len,feasible_parts))
        metric_rows.append({'batch':ix,'raw_attempts':len(raw),'new_unique_valid':len(cleaned),
                            'predicted':len(prediction),'new_feasible':len(accepted) if len(prediction) else 0,
                            'accumulated_feasible':n_safe})
        if journal is not None:
            journal.event('batch_complete',completed_units=ix,raw_attempts=total_raw,
                          valid_unique=unique_n,feasible=n_safe)
            if len(prediction):prediction.to_csv(journal.directory/f'batch_{ix:03d}_predicted.csv',index=False)
        if llm_rounds:
            from .round_supervisor import advise_round
            diagnostics=dict(metric_rows[-1])
            diagnostics['sampling_temperature']=float(getattr(sampler,'temperature',1.0))
            diagnostics['next_batch_size']=batch
            report=advise_round(cfg,diagnostics,enabled=True,
                                allow_batch_adjust=allow_batch_adjust)
            decisions.append({'batch':ix,**report})
            if report.get('applied'):
                if report['applied'].get('next_batch_size'):
                    batch=int(report['applied']['next_batch_size'])
                if report['applied'].get('next_temperature') is not None and hasattr(sampler,'temperature'):
                    sampler.temperature=float(report['applied']['next_temperature'])
            if journal is not None:journal.event('llm_round_review',batch=ix,review=report)
        if journal is not None:
            journal.save_checkpoint('fast',{'generator':kind,'preference':cfg.preference_mode,
                'requested':int(cfg.required_n),'corpus_sha256':corpus_hash(initial),
                'completed_units':ix,'raw_attempts':total_raw,'unique_new_valid':unique_n,
                'metrics':metric_rows,'seen':sorted(seen),'decisions':decisions,
                'next_batch_size':int(batch),'next_temperature':float(getattr(sampler,'temperature',1.0))})
        print(f'[Fast {kind} B{ix}] raw={len(raw)} unique={len(cleaned)} feasible={n_safe}/{cfg.required_n}',flush=True)
        if n_safe >= int(cfg.required_n):
            stop_reason='required_n_reached'
            break
    else:
        stop_reason='batch_budget_exhausted'
    if not metric_rows or (metric_rows and metric_rows[-1]['accumulated_feasible']<int(cfg.required_n)):
        stop_reason='sampling_budget_exhausted'
    feasible=pd.concat(feasible_parts,ignore_index=True) if feasible_parts else pd.DataFrame()
    if journal is not None:journal.event('capr_ranking',feasible=len(feasible))
    result=_rank(feasible,cfg, diagnostics_dir=journal.directory if journal else None)
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    sub=out/'three_generators'/kind/'fast_design'
    sub.mkdir(parents=True,exist_ok=True)
    metrics=pd.DataFrame(metric_rows)
    metrics.to_csv(sub/'batchwise_metrics.csv',index=False,encoding='utf-8-sig')
    if journal is not None:
        metrics.to_csv(journal.directory/'batchwise_metrics.csv',index=False,encoding='utf-8-sig')
    if pred_parts: pd.concat(pred_parts,ignore_index=True).to_csv(sub/'all_predicted.csv',index=False,encoding='utf-8-sig')
    result.to_csv(out/'agent_results.csv',index=False,encoding='utf-8-sig')
    meta={'mode':'fast_design','generator':kind,'stop_reason':stop_reason,
          'raw_attempts':int(total_raw),'unique_new_valid':int(unique_n),
          'feasible_unique':int(len(feasible)), 'returned':int(len(result)),
          'requested':int(cfg.required_n),'max_attempts':int(max_attempts),
          'batch_size':int(batch),'generator_weights':'saved fine-tuned checkpoint; no update during design',
          'feedback_updates':False,'llm_round_reviews':decisions,
          'ranking':'CAPR after hard constraints; Dv/Tdec posterior-spread adjustment',
          'initial_corpus_sha256':corpus_hash(initial),
          'note':'Quick design uses fixed generator weights and does not reproduce six-round feedback experiments.'}
    (sub/'run_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    if journal is not None:
        result.to_csv(journal.directory/'results.csv',index=False,encoding='utf-8-sig')
        journal.event('completed',status='complete',raw_attempts=total_raw,
                      valid_unique=unique_n,feasible=len(feasible))
    return result,{'metrics':metrics,'final_corpus_size':len(initial)},meta
