"""Faithful three-generator runner based on the supplied CAPR multigen code.

This module runs the ORIGINAL active_learning_track() scoring and incumbent
replacement logic, rather than re-implementing it inside the legacy v26 loop.
One selected generator and one selected preference are executed per web task.
"""
from __future__ import annotations

import sys
from pathlib import Path
import json
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from capr_core.paths import (
    GENERATION_SUITE as SUITE,
    PROPERTY_MODELS_DIR as MODELS,
    PROJECT_ROOT,
)

if str(SUITE) not in sys.path:
    sys.path.insert(0, str(SUITE))
INITIAL = SUITE / 'data' / 'finetune' / 'emsmiles_canonical_nostereo_unique_1329.csv'

def ready_check(kind):
    necessary = [MODELS/'dv_model.joblib', MODELS/'tdec_model.joblib', MODELS/'descriptor_schema.json']
    missing = [str(x) for x in necessary if not x.is_file()]
    if missing:
        raise FileNotFoundError('Copy your trained TabPFN deployment files into models/property_models. Missing: '+', '.join(missing))
    if kind in {'vae','transformer'}:
        matches = sorted((SUITE/'cache').glob(f'{kind}_n*_ep*.pt'))
        if not matches:
            raise FileNotFoundError(f'Missing {kind} pretraining checkpoint under generation_suite/cache/. Copy the original matching .pt file; pretraining will NOT run automatically.')
        if len(matches) != 1:
            raise RuntimeError(f'Multiple {kind} pretraining caches found: {matches}. Keep exactly one compatible cache per architecture.')
        return matches[0]
    return None

def _rows_to_frontend(ranked, cfg):
    if ranked is None or ranked.empty:
        return pd.DataFrame(columns=['SMILES','Dv','Tdec','SAScore','MolWt','is_feasible','capr_score'])
    df=ranked.copy()
    ren={'canonical_smiles':'SMILES','Dv_pred':'Dv','Tdec_pred':'Tdec'}
    df=df.rename(columns=ren)
    for original,alias in [('Dv_pred','Dv'),('Tdec_pred','Tdec')]:
        if original not in df and alias in df:df[original]=df[alias]
    # The suite uses the final-round CAPR ranking, and reports the same posterior
    # LCB penalty as the publication generator workflow.
    if 'capr_score' not in df.columns:
        df['capr_score']=pd.to_numeric(df.get('preference_score'),errors='coerce')
    df['MolWt']=[float(Descriptors.MolWt(m)) if (m:=Chem.MolFromSmiles(str(s))) is not None else float('nan') for s in df['SMILES']]
    mask=pd.Series(True,index=df.index)
    for key,bound,op in [('Dv',cfg.dv_min,'min'),('Tdec',cfg.tdec_min,'min'),('Dv',cfg.dv_max,'max'),('Tdec',cfg.tdec_max,'max'),('SAScore',cfg.sascore_max,'max')]:
        if bound is not None and key in df:
            a=pd.to_numeric(df[key],errors='coerce')
            mask &= (a>float(bound)) if op=='min' else (a<float(bound))
    df['is_feasible']=mask.astype(bool)
    if 'capr_rank' in df:
        df=df.sort_values(['is_feasible','capr_rank'],ascending=[False,True])
    return df.reset_index(drop=True)

def run_selected(cfg, output_dir, *, journal=None, resume=False, llm_rounds=False, allow_batch_adjust=False):
    """One generator × one preference, with original suite feedback/replacement.

    The agent's optional SAScore and upper thresholds are applied to *reported*
    final candidates. The source multigen track's feedback hard constraints
    are Dv/Tdec lower bounds. Do not claim these two stages are identical.
    """
    kind=cfg.generation_method
    if kind not in {'rnn','vae','transformer'}:
        raise ValueError('Unsupported integrated generator '+str(kind))
    if getattr(cfg, 'execution_mode', 'fast') == 'fast':
        required=[MODELS/'dv_model.joblib', MODELS/'tdec_model.joblib', MODELS/'descriptor_schema.json']
        missing=[str(x) for x in required if not x.is_file()]
        if missing: raise FileNotFoundError('Missing TabPFN deployment files: '+', '.join(missing))
        from .fast_design import run_fast
        return run_fast(cfg,output_dir,MODELS,journal=journal,resume=resume,
                        llm_rounds=llm_rounds,allow_batch_adjust=allow_batch_adjust)
    cache_path=ready_check(kind)
    from multigen.common import load_smiles, canonical_nostereo
    from multigen.generators import make_generator
    from multigen.neural import load_pretrain_cache
    from multigen.capr_al import active_learning_track

    initial=list(dict.fromkeys(c for s in load_smiles(INITIAL) if (c:=canonical_nostereo(s))))
    if len(initial)<2: raise RuntimeError('Fine-tuning SMILES CSV contains fewer than two valid molecules')
    seed=int(cfg.rnn_seed if cfg.rnn_seed is not None else 42)
    device='cuda' if __import__('torch').cuda.is_available() else 'cpu'
    cache=load_pretrain_cache(cache_path,device=device) if cache_path else None
    if cache is not None:
        if cache.get('kind')!=kind: raise RuntimeError('Pretraining cache kind mismatch')
        missing=set(''.join(initial))-set(cache['chars'])
        if missing: raise RuntimeError('Pretraining vocabulary lacks characters: '+repr(sorted(missing)))
        skipped=sum(len(s)>int(cache['cfg'].maxlen) for s in initial)
        if skipped:
            print(f'[WARNING] {skipped} of {len(initial)} corpus SMILES exceed the pretrained {kind} cache maxlen={cache["cfg"].maxlen}; the original generator implementation excludes them from neural fine-tuning, but they remain in the CAPR feedback corpus.')
    epochs=int(__import__('os').environ.get('CAPR_FINETUNE_EPOCHS','30'))
    gen=make_generator(kind,MODELS,epochs=epochs,batch=64,maxlen=120,device=device,
                       seed=seed,cache=cache,ft_lr=2e-4,temperature=1.0)
    preference={'Dv_preferred':'Dv','Balanced':'Balanced','Tdec_preferred':'Tdec'}[cfg.preference_mode]
    attempts=int(cfg.batch_size) if int(cfg.batch_size)>0 else 10000
    from .finetuned_generators import corpus_hash
    from .decision_inspection import constraint_audit, reliability_columns, pareto_flag, save_weight_analysis
    resume_state=None
    round_reviews=[]
    if journal is not None:
        journal.event('initializing',status='running',generator=kind)
        if resume:
            resume_state=journal.load_checkpoint('feedback')
            if resume_state:
                if resume_state.get('corpus_sha256')!=corpus_hash(initial):
                    raise RuntimeError('Cannot resume feedback: fine-tuning corpus changed')
                resume_state['checkpoint_dir']=str(journal.directory)
    def progress_cb(phase,**fields):
        if journal is not None:journal.event(phase,**fields)
    def cancel_cb():
        if journal is not None:journal.check_cancel()
    if resume_state and resume_state.get('next_temperature') is not None:
        gen.generation_temperature=float(resume_state['next_temperature'])
    def review_cb(round_metrics, round_number):
        if not llm_rounds:return None
        from .round_supervisor import advise_round
        diagnostics=dict(round_metrics)
        diagnostics['sampling_temperature']=float(gen.generation_temperature)
        advice=advise_round(cfg,diagnostics,enabled=True,
                            allow_batch_adjust=allow_batch_adjust)
        round_reviews.append({'round':round_number,**advice})
        if journal is not None:journal.event('llm_round_review',round=round_number,review=advice)
        if advice.get('applied') and advice['applied'].get('next_temperature') is not None:
            gen.generation_temperature=float(advice['applied']['next_temperature'])
        # Feedback protocol retains fixed raw attempts per round for reproducibility.
        return None
    def checkpoint_cb(payload,frames):
        if journal is None:return
        r=int(payload['completed_units'])
        for name,frame in frames.items():
            frame.to_csv(journal.directory/f'{name}_{r:03d}.csv',index=False)
        payload['corpus_sha256']=corpus_hash(initial)
        payload['next_temperature']=float(gen.generation_temperature)
        journal.save_checkpoint('feedback',payload)
    track=active_learning_track(initial,gen,preference,MODELS,
       rounds=int(cfg.max_rounds),sample_n=attempts,dv_min=cfg.dv_min,tdec_min=cfg.tdec_min,
       feedback_fraction=float(cfg.feedback_fraction),use_capr=True,
       update_corpus=bool(cfg.feedback_training),n_scan=int(cfg.n_scan_points),seed=seed,
       progress_callback=progress_cb,cancel_callback=cancel_cb,
       checkpoint_callback=checkpoint_cb,resume_state=resume_state,
       round_review_callback=review_cb)
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    sub=out/'three_generators'/kind/preference
    sub.mkdir(parents=True,exist_ok=True)
    for key,filename in [('metrics','roundwise_metrics.csv'),('ranked_all','all_rounds_capr_ranked.csv'),('feedback_all','all_rounds_feedback_selected.csv'),('predicted_all','all_rounds_predictions.csv'),('raw_all','all_rounds_raw_attempts.csv'),('replacement_eligible_all','all_rounds_replacement_eligible.csv')]:
        val=track.get(key)
        if val is not None: val.to_csv(sub/filename,index=False,encoding='utf-8-sig')
    # Round-to-round Top-k turnover is distinct from the weight-axis Top-k scan.
    all_ranked=track['ranked_all']
    if len(all_ranked) and {'round','capr_rank','canonical_smiles'}.issubset(all_ranked.columns):
        overlap=[];previous=None
        for rr in sorted(pd.to_numeric(all_ranked['round'],errors='coerce').dropna().unique()):
            subset=all_ranked.loc[all_ranked['round']==rr].sort_values('capr_rank')
            names=set(subset['canonical_smiles'].head(int(cfg.required_n)).dropna().astype(str))
            overlap.append({'round':int(rr),'topk_size':len(names),
                'topk_jaccard_vs_previous':(len(names&previous)/max(1,len(names|previous))) if previous is not None else None,
                'entered_since_previous':len(names-previous) if previous is not None else None,
                'left_since_previous':len(previous-names) if previous is not None else None})
            previous=names
        pd.DataFrame(overlap).to_csv((journal.directory if journal is not None else sub)/'topk_roundwise_changes.csv',index=False,encoding='utf-8-sig')
    if journal is not None and track.get('metrics') is not None:
        track['metrics'].to_csv(journal.directory/'roundwise_metrics.csv',index=False,encoding='utf-8-sig')
    ranked=track['ranked_all']
    if len(ranked) and 'round' in ranked:
        ranked=ranked[ranked['round']==max(ranked['round'])]
    df=_rows_to_frontend(ranked,cfg)
    if len(df):
        df=constraint_audit(df,cfg)
        df=reliability_columns(df,cfg,PROJECT_ROOT/'models'/'property_models'/'reference_training_smiles.csv')
        # CPF refers to the displayed feasible candidate pool, not the full
        # initial corpus or the unconstrained Pareto front.
        df['is_constrained_pareto']=False
        feas=df[df['constraints_pass']].copy()
        if len(feas) and all(x in feas.columns for x in ('Dv_lcb','Tdec_lcb')):
            df.loc[feas.index,'is_constrained_pareto']=pareto_flag(feas,'Dv_lcb','Tdec_lcb')
            if all(x in feas.columns for x in ('z_main','z_aux')):
                save_weight_analysis(feas,journal.directory if journal is not None else sub,
                                     n_scan=cfg.n_scan_points,top_k=cfg.required_n)
    df.to_csv(out/'agent_results.csv',index=False,encoding='utf-8-sig')
    meta={'generator':kind,'preference':preference,'seed':seed,
          'initial_corpus_size':len(initial),'final_corpus_size':track['final_corpus_size'],
          'feedback_protocol':'multigen.active_learning_track',
          'predictor':'TabPFN_RDKit2D_full_data_deployment',
          'sampling_temperature_last':float(gen.generation_temperature),
          'llm_round_reviews':round_reviews,
          'initial_corpus_sha256':corpus_hash(initial),
          'note':'SAScore/upper-bound filters apply to final display, NOT the multigen feedback loop'}
    (sub/'run_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    if journal is not None:
        journal.event('completed',status='complete',completed_units=len(track['metrics']))
    return df,track,meta
