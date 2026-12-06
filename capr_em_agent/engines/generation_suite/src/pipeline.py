from __future__ import annotations
from pathlib import Path
import uuid, json, shutil
import numpy as np
import pandas as pd

from src.utils.io import ensure_dir, write_json, make_zip, read_smiles_file
from src.templates_engine.template_runner import load_templates, run_template_generation
from src.rnn.user_rnn_adapter import UserRNNAdapter, backend_status, smiles_from_corpus_file, prepare_finetune_corpus
from src.properties.predictor import predict_properties
from src.properties.diagnostics import (
    run_property_model_diagnostics, save_diagnostics_report, assert_diagnostics_passed,
    diagnose_input_feature_matrix, diagnostics_failure_message,
)
from src.capr.capr_engine import apply_constraints, capr_rank, capr_sensitivity, select_feedback
from src.plotting.figures import plot_template_stats, plot_rnn_metrics, plot_al_metrics, plot_capr_scatter, plot_sensitivity, plot_generator_trajectory, plot_generator_benchmark
from multigen.benchmark import benchmark_track
from multigen.capr_al import _bootstrap_members, _replace_members

BASE=Path(__file__).resolve().parents[1]
TEMPLATE_PATH=BASE/'data/templates/reaction_templates.csv'
SEED_PATH=BASE/'data/seeds/seed_smiles.csv'
OUTPUT_ROOT=BASE/'outputs/runs'

# Three CAPR preference directions; each is an independent feedback stream.
PREFERENCE_TRACKS = ['Dv', 'Balanced', 'Tdec']


def new_run_dir(prefix):
    run_id=f'{prefix}_{uuid.uuid4().hex[:10]}'
    out=ensure_dir(OUTPUT_ROOT/run_id)
    return run_id,out


def _params_bool(params, key, default=False):
    val=str(params.get(key, default)).lower()
    return val in {'1','true','yes','on'}


def _save_config(out, params, extra=None):
    ensure_dir(out/'config')
    cfg=dict(params or {})
    if extra: cfg.update(extra)
    write_json(out/'config/workflow_config.json', cfg)


def _run_property_model_preflight(out: Path, update, stage: str='pre-run', smoke_smiles=None) -> dict:
    """Run strict ML/schema diagnostics before any property-guided generation."""
    update(None, f'{stage}: checking RDKit/schema/model consistency before property prediction')
    diag = run_property_model_diagnostics(BASE/'models/property_models', smoke_smiles=smoke_smiles)
    save_diagnostics_report(diag, out, prefix='property_model_preflight')
    summary = diag.get('summary', {})
    update(None, f"{stage}: property-model diagnostics status={diag.get('overall_status')} "
                 f"(pass={summary.get('n_pass', 0)}, warn={summary.get('n_warn', 0)}, fail={summary.get('n_fail', 0)})")
    assert_diagnostics_passed(diag)
    return diag


def _save_round_input_diagnostics(rdir: Path, smiles, round_id: int) -> dict:
    diag = diagnose_input_feature_matrix(smiles, BASE/'models/property_models', label=f'round_{round_id:02d}_prediction_input')
    save_diagnostics_report(diag, rdir, prefix=f'round_{round_id:02d}_prediction_input')
    # Hard feature/schema failures should stop. Empty generated batches are recorded but not treated as ML inconsistency.
    if diag.get('status') == 'fail':
        raise RuntimeError(diagnostics_failure_message({'sections': {'input_feature_matrix': diag}, 'overall_status': 'fail', 'blocking': True}))
    return diag


def _corpus_from_products(products: pd.DataFrame, out_dir: Path, prefix='template_finetune') -> dict:
    col='canonical_smiles' if 'canonical_smiles' in products.columns else ('SMILES' if 'SMILES' in products.columns else products.columns[0])
    smiles=[s for s in products[col].astype(str).tolist() if s and s.lower()!='nan']
    return prepare_finetune_corpus(smiles, out_dir/'rnn_corpus', prefix=prefix)


def template_generation_task(update, seed_file=None, selected_ids=None, params=None):
    params=params or {}
    run_id,out=new_run_dir('template_generation')
    _save_config(out, params, {'selected_template_ids': selected_ids})
    update(5,'Loading seed SMILES and reaction templates')
    seeds=read_smiles_file(seed_file) if seed_file else pd.read_csv(SEED_PATH)
    templates=load_templates(TEMPLATE_PATH)
    update(20,f'Running selected SMARTS templates on {len(seeds)} seed molecules')
    products,stats,failures=run_template_generation(seeds,templates,selected_ids=selected_ids,
        max_products_per_seed=int(params.get('max_products_per_seed',50)),
        element_filter=params.get('element_filter','CHNO'), keep_invalid=True,
        max_match_sites=int(params.get('max_match_sites',10)))
    update(55,'Saving template-generation tables and RNN fine-tuning corpus')
    ensure_dir(out/'template_generation')
    products.to_csv(out/'template_products.csv',index=False,encoding='utf-8-sig')
    stats.to_csv(out/'template_statistics.csv',index=False,encoding='utf-8-sig')
    failures.to_csv(out/'template_failures.csv',index=False,encoding='utf-8-sig')
    if len(products):
        corpus_info=_corpus_from_products(products,out,prefix='template_finetune')
    else:
        corpus_info={'n_smiles':0,'csv':'','smi':''}
    update(72,'Rendering template-generation figures')
    plot_template_stats(stats,out)
    summary={'run_id':run_id,'mode':'template_generation','n_seeds':int(len(seeds)),'n_templates':int(len(selected_ids or templates)),
             'n_products':int(len(products)),'n_unique_products':int(products['canonical_smiles'].nunique()) if len(products) else 0,
             'n_failures':int(len(failures)),'rnn_finetune_corpus_size':int(corpus_info.get('n_smiles',0)),
             'rnn_finetune_corpus_csv':corpus_info.get('csv','')}
    write_json(out/'summary.json',summary)
    update(90,'Packaging result archive')
    make_zip(out,'template_generation_results.zip')
    return {'run_id':run_id,'out_dir':str(out),'result_url':f'/results/{run_id}','summary':summary}


def rnn_finetune_task(update, corpus_file, params=None):
    params=params or {}
    run_id,out=new_run_dir('rnn_finetune')
    _save_config(out, params, {'corpus_file': str(corpus_file), 'backend_status': backend_status()})
    update(5,'Preparing RNN fine-tuning corpus from template-generated molecules')
    corpus=smiles_from_corpus_file(corpus_file)
    allow_fallback=False
    adapter=UserRNNAdapter(allow_builtin_fallback=allow_fallback)
    update(15,f'Calling user RNN backend for fine-tuning on {len(corpus)} molecules')
    rnn_result=adapter.finetune(corpus,out/'rnn',params=params,progress=lambda m:update(None,m))
    update(60,'Calling user RNN backend for molecular sampling')
    samples=adapter.sample(rnn_result.checkpoint,rnn_result.vocab,out/'rnn_sampling',params=params,progress=lambda m:update(None,m))
    samples.to_csv(out/'rnn_sampled_smiles.csv',index=False,encoding='utf-8-sig')
    update(78,'Rendering RNN sampling quality figures')
    plot_rnn_metrics(samples,out)
    summary={'run_id':run_id,'mode':'rnn_finetune_user_backend','n_corpus':len(corpus),'n_sampled':len(samples),
             'backend_mode':rnn_result.mode,'backend_log':rnn_result.backend_log,
             'checkpoint':rnn_result.checkpoint,
             'validity':float(samples['valid'].mean()) if len(samples) and 'valid' in samples else 0,
             'uniqueness':float(samples['unique'].mean()) if len(samples) and 'unique' in samples else 0}
    write_json(out/'summary.json',summary)
    update(92,'Packaging result archive')
    make_zip(out,'rnn_finetune_results.zip')
    return {'run_id':run_id,'out_dir':str(out),'result_url':f'/results/{run_id}','summary':summary}


def _constraints_from_params(params):
    # No SAScore. Hard constraints are OFF by default; user opts in via flags.
    return [
        {'column':'Dv_pred','op':'>','threshold':float(params.get('dv_min',7500)),'enabled':str(params.get('use_dv_constraint','off')).lower() not in ('off','false','0')},
        {'column':'Tdec_pred','op':'>','threshold':float(params.get('tdec_min',212)),'enabled':str(params.get('use_tdec_constraint','off')).lower() not in ('off','false','0')},
    ]


def _capr_objectives_from_preference(params):
    # Soft CAPR objectives are Dv and Tdec (both maximized); no SAScore objective.
    return 'Dv_pred', 'Tdec_pred', 'max', 'max'


def active_learning_task(update, corpus_file, params=None):
    params=params or {}
    run_id,out=new_run_dir('capr_active_learning')
    _save_config(out, params, {'corpus_file': str(corpus_file), 'backend_status': backend_status()})
    rounds=int(params.get('rounds',6)); sample_n=int(params.get('sample_n',500))
    feedback_fraction=float(params.get('feedback_fraction',0.5))
    preferences=list(PREFERENCE_TRACKS)
    n_scan=int(params.get('n_scan',501)); w_low=float(params.get('w_low',0.33)); w_high=float(params.get('w_high',0.67))
    constraints=_constraints_from_params(params)
    dv_on = next((c['enabled'] for c in constraints if c['column']=='Dv_pred'), False)
    td_on = next((c['enabled'] for c in constraints if c['column']=='Tdec_pred'), False)
    dv_min = float(params.get('dv_min',7500)) if dv_on else None
    tdec_min = float(params.get('tdec_min',212)) if td_on else None
    base_corpus=smiles_from_corpus_file(corpus_file)
    base_corpus=list(pd.Series(base_corpus).dropna().astype(str).drop_duplicates())
    if len(base_corpus)<5: raise ValueError('Active learning requires a corpus with at least five valid SMILES.')
    preflight_diag = _run_property_model_preflight(out, update, stage='Active learning preflight', smoke_smiles=base_corpus[:50])
    allow_fallback=False
    adapter=UserRNNAdapter(allow_builtin_fallback=allow_fallback)
    main, aux, main_dir, aux_dir = _capr_objectives_from_preference(params)
    all_metrics=[]; all_ranked=[]; all_sensitivity=[]; all_feedback=[]
    total_steps=len(preferences)*rounds
    step_index=0

    for pref in preferences:
        track_dir=ensure_dir(out/f'active_learning/{pref}')
        members=_bootstrap_members(
            list(base_corpus), pref, BASE/'models/property_models',
            dv_min, tdec_min, False, n_scan)
        train_corpus=[m['smiles'] for m in members]
        seen=set(base_corpus)
        current_checkpoint=None; current_vocab=None
        for r in range(1,rounds+1):
            step_index+=1
            base_progress=5 + int((step_index-1)*88/max(1,total_steps))
            rdir=ensure_dir(track_dir/f'round_{r:02d}')
            update(base_progress, f'[{pref}] Round {r}/{rounds}: strict original-token RNN fine-tuning on {pref} track corpus ({len(train_corpus)} SMILES)')
            rnn_result=adapter.finetune(train_corpus,rdir/'rnn_update',params={**params,'checkpoint_in':current_checkpoint or params.get('base_checkpoint','')},progress=lambda m:update(None,f'[{pref}] Round {r}: {m}'))
            current_checkpoint=rnn_result.checkpoint; current_vocab=rnn_result.vocab
            update(base_progress+8, f'[{pref}] Round {r}/{rounds}: sampling {sample_n} SMILES with strict original-token user RNN')
            samples=adapter.sample(current_checkpoint,current_vocab,rdir/'sampling',params={**params,'sample_n':sample_n},progress=lambda m:update(None,f'[{pref}] Round {r}: {m}'))
            samples['round']=r; samples['preference']=pref
            valid=samples[samples['valid']].copy()
            valid['novel']=~valid['canonical_smiles'].isin(seen)
            update(base_progress+14, f'[{pref}] Round {r}/{rounds}: checking prediction-input descriptors, then predicting Dv and Tdec')
            if len(valid):
                _save_round_input_diagnostics(rdir, valid['canonical_smiles'].astype(str).tolist(), r)
            else:
                _save_round_input_diagnostics(rdir, [], r)
            pred=predict_properties(valid, models_dir=BASE/'models/property_models')
            pred['round']=r; pred['preference']=pref
            if dv_min is not None:
                pred['Dv_pass']=pd.to_numeric(pred.get('Dv_pred', pd.Series(index=pred.index, dtype=float)), errors='coerce')>dv_min
            else:
                pred['Dv_pass']=True
            if tdec_min is not None:
                pred['Tdec_pass']=pd.to_numeric(pred.get('Tdec_pred', pd.Series(index=pred.index, dtype=float)), errors='coerce')>tdec_min
            else:
                pred['Tdec_pass']=True
            pred['constraint_pass']=apply_constraints(pred,constraints)
            feasible=pred[pred['constraint_pass']].copy()
            update(base_progress+22, f'[{pref}] Round {r}/{rounds}: CAPR weight scan, {pref} ranking and sensitivity analysis ({len(feasible)} feasible molecules)')
            ranked=capr_rank(feasible, main=main, aux=aux, main_dir=main_dir, aux_dir=aux_dir, preference=pref, n_scan=n_scan, w_low=w_low, w_high=w_high, feedback_fraction=feedback_fraction)
            sensitivity=capr_sensitivity(ranked, main=main, aux=aux, preference=pref, base_feedback_fraction=feedback_fraction)
            if len(sensitivity): sensitivity['round']=r; sensitivity['preference']=pref
            update(base_progress+26, f'[{pref}] Round {r}/{rounds}: selecting CAPR top {feedback_fraction:.0%} under {pref} preference for next round')
            # Equal-number half-corpus replacement: top k new molecules replace
            # the k lowest-scored members; corpus size stays fixed.
            k=max(1, int(np.floor(len(members)*feedback_fraction)))
            feedback=ranked.head(min(k,len(ranked))).copy()
            if len(feedback):
                feedback['preference']=pref
                feedback['feedback_type']=f'{pref}_top{feedback_fraction:.0%}_replaces_bottom'
                members,_rep=_replace_members(members, feedback, r)
                train_corpus=[m['smiles'] for m in members]
                prepare_finetune_corpus(train_corpus, rdir/'feedback_corpus', prefix=f'{pref}_round_{r:02d}_feedback_fixed_vocab')
            if len(valid):
                seen |= set(valid['canonical_smiles'].dropna().astype(str))
            diag = {
                'preference': pref, 'round': r,
                'training_corpus_size': int(len(train_corpus)),
                'raw_sampled_rows': int(len(samples)),
                'valid_rows': int(samples['valid'].sum()) if 'valid' in samples.columns and len(samples) else 0,
                'property_rows': int(len(pred)),
                'feasible_rows': int(len(feasible)),
                'feedback_top50_rows': int(len(feedback)),
                'next_training_corpus_size': int(len(train_corpus)),
                'rnn_checkpoint': str(current_checkpoint), 'rnn_vocab': str(current_vocab),
                'rnn_backend_mode': str(rnn_result.mode),
            }
            (rdir/'round_diagnostics.json').write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding='utf-8')
            samples.to_csv(rdir/'generated_smiles.csv',index=False,encoding='utf-8-sig')
            pred.to_csv(rdir/'predicted_properties.csv',index=False,encoding='utf-8-sig')
            ranked.to_csv(rdir/'capr_ranked.csv',index=False,encoding='utf-8-sig')
            feedback.to_csv(rdir/'feedback_top50.csv',index=False,encoding='utf-8-sig')
            sensitivity.to_csv(rdir/'capr_weight_sensitivity.csv',index=False,encoding='utf-8-sig')
            if len(ranked):
                ranked.to_csv(out/f'{pref}_round_{r:02d}_capr_ranked.csv',index=False,encoding='utf-8-sig')
                all_ranked.append(ranked.copy())
            if len(feedback):
                all_feedback.append(feedback.copy())
            if len(sensitivity):
                sensitivity.to_csv(out/f'{pref}_round_{r:02d}_weight_sensitivity.csv',index=False,encoding='utf-8-sig')
                all_sensitivity.append(sensitivity.copy())
            all_metrics.append({'preference':pref,'round':r,'sampled':len(samples),
                            'validity':float(samples['valid'].mean()) if len(samples) else 0,
                            'uniqueness':float(samples['unique'].mean()) if len(samples) else 0,
                            'novelty':float(valid['novel'].mean()) if len(valid) else 0,
                            'returned_fraction':float(len(feasible)/max(1,len(samples))),
                            'dv_pass_fraction':float(pred['Dv_pass'].mean()) if len(pred) else 0,
                            'tdec_pass_fraction':float(pred['Tdec_pass'].mean()) if len(pred) else 0,
                            'n_feasible':len(feasible),'n_feedback_top50':len(feedback),
                            'n_next_training_corpus':len(train_corpus),
                            'mean_Dv':float(feasible['Dv_pred'].mean()) if len(feasible) else None,
                            'mean_Tdec':float(feasible['Tdec_pred'].mean()) if len(feasible) else None,
                            'mean_CAPR':float(ranked['capr_score'].mean()) if len(ranked) else None,
                            'top10_CAPR':float(ranked.head(10)['capr_score'].mean()) if len(ranked) else None,
                            'rnn_backend_mode':rnn_result.mode})
        (track_dir/'track_summary.json').write_text(json.dumps(
            {'preference':pref,'rounds':rounds,'final_corpus_size':len(train_corpus)}, ensure_ascii=False, indent=2), encoding='utf-8')

    metrics_df=pd.DataFrame(all_metrics); metrics_df.to_csv(out/'roundwise_metrics.csv',index=False,encoding='utf-8-sig')
    ranked_all=pd.concat(all_ranked, ignore_index=True) if all_ranked else pd.DataFrame()
    ranked_all.to_csv(out/'all_rounds_capr_ranked.csv',index=False,encoding='utf-8-sig')
    sens_all=pd.concat(all_sensitivity, ignore_index=True) if all_sensitivity else pd.DataFrame()
    sens_all.to_csv(out/'all_rounds_weight_sensitivity.csv',index=False,encoding='utf-8-sig')
    update(90,'Rendering paper-style trajectory, benchmark figures and CAPR figures')
    fig_dir=ensure_dir(out/'figures')
    feedback_all=pd.concat(all_feedback, ignore_index=True) if all_feedback else pd.DataFrame()
    if len(ranked_all):
        plot_generator_trajectory(ranked_all, fig_dir, stem='rnn_capr_generation_trajectories',
                                  preferences=PREFERENCE_TRACKS, dv_min=dv_min, tdec_min=tdec_min,
                                  df_feedback=feedback_all if len(feedback_all) else None)
    if len(feedback_all):
        feedback_all.to_csv(out/'all_rounds_feedback_top50.csv',index=False,encoding='utf-8-sig')
        bench=benchmark_track(ranked_all, feedback_all, train_smiles=base_corpus)
        if len(bench):
            bench.to_csv(out/'roundwise_benchmark.csv',index=False,encoding='utf-8-sig')
            plot_generator_benchmark(bench, fig_dir, stem='rnn_generator_benchmark_roundwise')
    plot_al_metrics(metrics_df,out)
    if not ranked_all.empty: plot_capr_scatter(ranked_all,out)
    if not sens_all.empty: plot_sensitivity(sens_all.groupby('W_LOW',as_index=False)[['topk_overlap_ratio','class_consistency','rank_spearman']].mean(),out)
    last=all_metrics[-1] if all_metrics else {}
    summary={'run_id':run_id,'mode':'capr_active_learning_3pref_strict_original_token_user_rnn','rounds':rounds,
             'preferences':preferences,'feedback_fraction':feedback_fraction,
             'dv_min':dv_min,'tdec_min':tdec_min,'n_scan':n_scan,'W_LOW':w_low,'W_HIGH':w_high,
             'final_training_corpus_sizes':{pr:(out/f'active_learning/{pr}/track_summary.json').exists() for pr in preferences},
             'last_metrics':last,
             'property_model_preflight_status': preflight_diag.get('overall_status', 'unknown'),
             'property_model_preflight_summary': preflight_diag.get('summary', {}),
             'backend_status':backend_status()}
    write_json(out/'summary.json',summary)
    update(97,'Packaging result archive')
    make_zip(out,'capr_active_learning_results.zip')
    return {'run_id':run_id,'out_dir':str(out),'result_url':f'/results/{run_id}','summary':summary}


def full_pipeline_task(update, seed_file=None, selected_ids=None, params=None):
    params=params or {}
    run_id,out=new_run_dir('full_rt_rnn_capr')
    _save_config(out, params, {'selected_template_ids': selected_ids, 'backend_status': backend_status()})
    _run_property_model_preflight(out, update, stage='Full pipeline preflight')
    update(4,'Stage I: loading seed SMILES and selected reaction templates')
    seeds=read_smiles_file(seed_file) if seed_file else pd.read_csv(SEED_PATH)
    templates=load_templates(TEMPLATE_PATH)
    update(12,'Stage I: reaction-template molecular expansion')
    products,stats,failures=run_template_generation(seeds,templates,selected_ids=selected_ids,
        max_products_per_seed=int(params.get('max_products_per_seed',30)),element_filter=params.get('element_filter','CHNO'),keep_invalid=True)
    products.to_csv(out/'template_products.csv',index=False,encoding='utf-8-sig')
    stats.to_csv(out/'template_statistics.csv',index=False,encoding='utf-8-sig')
    failures.to_csv(out/'template_failures.csv',index=False,encoding='utf-8-sig')
    if products.empty:
        raise ValueError('No template products were generated; adjust template selection or seed SMILES.')
    corpus_info=_corpus_from_products(products,out,prefix='template_finetune')
    update(22,f'Stage I complete: {corpus_info["n_smiles"]} molecules saved as RNN fine-tuning corpus')
    # Use the generated corpus as initial AL corpus; the AL function will call the user RNN backend round by round.
    payload=active_learning_task(lambda p,m,s=None: update(p if p is not None else None, m), corpus_info['csv'], params=params)
    # active_learning_task creates a separate run; copy its key files into this run for a complete package.
    al_out=OUTPUT_ROOT/payload['run_id']
    for p in al_out.iterdir():
        if p.is_file():
            shutil.copy2(p, out/p.name)
    for d in ['active_learning','config']:
        if (al_out/d).exists():
            if (out/d).exists(): shutil.rmtree(out/d)
            shutil.copytree(al_out/d, out/d)
    update(94,'Rendering template-generation figures and packaging full workflow results')
    plot_template_stats(stats,out)
    summary=json.loads((out/'summary.json').read_text(encoding='utf-8')) if (out/'summary.json').exists() else {}
    summary.update({'run_id':run_id,'mode':'full_rt_rnn_capr_user_backend','n_template_products':int(len(products)), 'rnn_finetune_corpus_size':int(corpus_info['n_smiles'])})
    write_json(out/'summary.json',summary)
    make_zip(out,'full_rt_rnn_capr_results.zip')
    return {'run_id':run_id,'out_dir':str(out),'result_url':f'/results/{run_id}','summary':summary}
