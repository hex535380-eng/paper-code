from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.utils.io import ensure_dir

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.linewidth':0.9,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':450})
COLORS={'blue':'#2563EB','cyan':'#0891B2','green':'#059669','orange':'#EA7A2A','red':'#C2410C','grey':'#CBD5E1','black':'#111827','purple':'#7C3AED'}

def _box(ax):
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.9); s.set_color('black')
    ax.tick_params(direction='in', length=3, width=0.8)
    ax.grid(ls='--', lw=.4, alpha=.18)

def _save(fig,out_dir,stem):
    out_dir=ensure_dir(out_dir); files=[]
    for ext in ['png','pdf','svg']:
        p=Path(out_dir)/f'{stem}.{ext}'
        fig.savefig(p,bbox_inches='tight',pad_inches=0.04)
        files.append(p.name)
    plt.close(fig); return files

def plot_template_stats(stats, out_dir):
    files=[]
    if stats is None or stats.empty: return files
    fam=stats.groupby('template_family',as_index=False)['n_unique_products'].sum().sort_values('n_unique_products')
    fig,ax=plt.subplots(figsize=(6.3,3.6))
    ax.barh(fam['template_family'],fam['n_unique_products'],color=COLORS['blue'],alpha=.85)
    ax.set_xlabel('Unique products'); ax.set_ylabel('Template family'); ax.set_title('Reaction-template product contribution')
    _box(ax); files += _save(fig,out_dir,'template_family_contribution')
    return files

def plot_rnn_metrics(samples,out_dir):
    files=[]
    if samples is None or samples.empty: return files
    vals=[samples['valid'].mean() if 'valid' in samples else 0, samples['unique'].mean() if 'unique' in samples else 0]
    if 'novel' in samples: vals.append(samples['novel'].mean()); labs=['Validity','Uniqueness','Novelty']
    else: labs=['Validity','Uniqueness']
    fig,ax=plt.subplots(figsize=(4.8,3.2))
    ax.bar(labs, vals, color=[COLORS['green'], COLORS['blue'], COLORS['orange']][:len(vals)], alpha=.88)
    ax.set_ylim(0,1.05); ax.set_ylabel('Fraction'); ax.set_title('RNN sampling quality')
    for i,v in enumerate(vals): ax.text(i,v+.03,f'{v:.2f}',ha='center',fontweight='bold')
    _box(ax); files += _save(fig,out_dir,'rnn_sampling_metrics')
    return files

def plot_al_metrics(metrics, out_dir):
    files=[]
    if metrics is None or metrics.empty: return files
    fig,ax=plt.subplots(figsize=(6.8,3.7))
    for col,color in [('validity','green'),('uniqueness','blue'),('novelty','orange'),('returned_fraction','red')]:
        if col in metrics: ax.plot(metrics['round'], metrics[col], marker='o', lw=1.9, label=col.replace('_',' '), color=COLORS[color])
    ax.set_xlabel('AL round'); ax.set_ylabel('Fraction'); ax.set_ylim(-.03,1.05); ax.set_title('Round-wise generative metrics'); ax.legend(frameon=False,ncol=2)
    _box(ax); files += _save(fig,out_dir,'al_roundwise_generative_metrics')
    if {'round','mean_Dv','mean_Tdec','mean_SAScore'}.issubset(metrics.columns):
        fig,ax=plt.subplots(figsize=(6.8,3.7))
        ax.plot(metrics['round'], metrics['mean_Dv'], marker='o', color=COLORS['blue'], label='mean Dv')
        ax2=ax.twinx(); ax2.plot(metrics['round'], metrics['mean_Tdec'], marker='s', color=COLORS['orange'], label='mean Tdec')
        ax.set_xlabel('AL round'); ax.set_ylabel('Dv'); ax2.set_ylabel('Tdec'); ax.set_title('Property evolution of generated candidates')
        _box(ax); files += _save(fig,out_dir,'al_property_evolution')
    if {'round','mean_CAPR','top10_CAPR'}.issubset(metrics.columns):
        fig,ax=plt.subplots(figsize=(6.8,3.7))
        ax.plot(metrics['round'], metrics['mean_CAPR'], marker='o', color=COLORS['purple'], label='mean CAPR score')
        ax.plot(metrics['round'], metrics['top10_CAPR'], marker='s', color=COLORS['black'], label='top-10 mean CAPR')
        ax.set_xlabel('AL round'); ax.set_ylabel('CAPR score'); ax.set_title('CAPR-score enrichment across rounds'); ax.legend(frameon=False)
        _box(ax); files += _save(fig,out_dir,'al_capr_score_evolution')
    if {'round','dv_pass_fraction','tdec_pass_fraction','sas_pass_fraction','returned_fraction'}.issubset(metrics.columns):
        fig,ax=plt.subplots(figsize=(6.8,3.7))
        for col,color in [('dv_pass_fraction','blue'),('tdec_pass_fraction','orange'),('sas_pass_fraction','green'),('returned_fraction','red')]:
            ax.plot(metrics['round'], metrics[col], marker='o', lw=1.7, color=COLORS[color], label=col.replace('_',' '))
        ax.set_xlabel('AL round'); ax.set_ylabel('Fraction'); ax.set_ylim(-.03,1.05); ax.set_title('Constraint-pass fractions'); ax.legend(frameon=False,ncol=2)
        _box(ax); files += _save(fig,out_dir,'al_constraint_pass_fractions')
    return files

def plot_capr_scatter(df,out_dir):
    files=[]
    if df is None or df.empty or not {'Dv_pred','Tdec_pred','SAScore','CAPR_feedback'}.issubset(df.columns): return files
    fig,ax=plt.subplots(figsize=(5.4,4.1))
    ax.scatter(df['Dv_pred'],df['Tdec_pred'],s=12,c=COLORS['grey'],alpha=.65,label='Generated feasible')
    fb=df[df['CAPR_feedback']]
    if len(fb): ax.scatter(fb['Dv_pred'],fb['Tdec_pred'],s=50,facecolor='none',edgecolor=COLORS['orange'],lw=1.2,label='Selected CAPR feedback')
    ax.set_xlabel('Predicted Dv'); ax.set_ylabel('Predicted Tdec'); ax.set_title('CAPR feedback region'); ax.legend(frameon=False)
    _box(ax); files += _save(fig,out_dir,'capr_feedback_scatter')
    if 'capr_label' in df.columns:
        counts=df.groupby(['round','capr_label']).size().reset_index(name='n') if 'round' in df.columns else df.groupby('capr_label').size().reset_index(name='n')
        if 'round' in counts.columns:
            piv=counts.pivot(index='round',columns='capr_label',values='n').fillna(0)
            fig,ax=plt.subplots(figsize=(6.8,3.7))
            piv.plot(kind='bar', stacked=True, ax=ax, color=[COLORS['orange'],COLORS['green'],COLORS['blue'],COLORS['purple']][:len(piv.columns)])
            ax.set_xlabel('AL round'); ax.set_ylabel('Number of feasible molecules'); ax.set_title('CAPR preference composition'); ax.legend(frameon=False)
            _box(ax); files += _save(fig,out_dir,'capr_preference_composition')
    return files

def plot_sensitivity(sens, out_dir):
    files=[]
    if sens is None or sens.empty: return files
    fig,ax=plt.subplots(figsize=(6.5,3.6))
    for col,color in [('topk_overlap_ratio','black'),('class_consistency','green'),('rank_spearman','blue')]:
        if col in sens.columns:
            ax.plot(sens['W_LOW'], sens[col], lw=1.7, color=COLORS[color], label=col.replace('_',' '))
    ax.axvline(0.33, ls='--', lw=1.0, color=COLORS['red'])
    ax.set_xlabel('W_LOW'); ax.set_ylabel('Stability metric'); ax.set_ylim(-.05,1.05); ax.set_title('CAPR preference-boundary sensitivity')
    ax.legend(frameon=False); _box(ax); files += _save(fig,out_dir,'capr_weight_sensitivity')
    return files


# --------------------------------------------------------------------------- #
# Paper-style per-generator result figures (Dv/Tdec trajectories under three preferences)
# --------------------------------------------------------------------------- #
ROUND_MARKERS = ['o', 's', '^', 'D', 'v', 'P']
ROUND_COLORS = ['#2563EB', '#0891B2', '#059669', '#EA7A2A', '#C2410C', '#7C3AED']
PANEL_LETTERS = ['(g)', '(h)', '(i)']
PANEL_LABELS = ['Dv', 'Balanced', 'Tdec']

# Publication display names for the three generators.
GENERATOR_TITLES = {
    'rnn': 'RNN (SMILES, corpus-guided)',
    'transformer': 'Transformer (SMILES, corpus-guided)',
    'vae': 'SMILES-VAE (corpus-guided)',
}


def gtitle(g):
    return GENERATOR_TITLES.get(str(g), str(g))


def _round_medians(df):
    med = df.groupby('round').agg(Dv=('Dv_pred', 'median'), Tdec=('Tdec_pred', 'median')).reset_index()
    return med.sort_values('round')


OVERALL_TITLE = 'CAPR-Guided Generation — Overall Candidate Median Trajectory'
FEEDBACK_TITLE = 'CAPR-Guided Generation — Feedback Top-N Median Trajectory'
COMBINED_TITLE = 'CAPR-Guided Preference-Directed Molecular Generation Trajectories'


def plot_generator_trajectory(df_all, out_dir, stem='capr_generation_trajectories',
                              preferences=None, dv_min=7500.0, tdec_min=212.0,
                              df_feedback=None, traj_mode='split'):
    """CAPR trajectory figure(s), one panel per preference.

    x = predicted Dv (m s^-1), y = predicted Tdec (deg C), with a per-round
    candidate scatter R1..R6 and dashed constraint lines. Two trajectory layers
    exist: the OVERALL candidate median (gray line + yellow circles + start/final
    stars) and the FEEDBACK top-N median (orange line, what CAPR actually replaced
    into the corpus).

    traj_mode:
      'split'    -> two SEPARATE figures: {stem}_overall and {stem}_feedback
                    (default; the two layers no longer overlay).
      'combined' -> legacy single figure with both layers overlaid (stem).
      'overall'  -> only the overall candidate median figure (stem).
      'feedback' -> only the feedback top-N median figure (stem).
    """
    files = []
    if df_all is None or df_all.empty or 'Dv_pred' not in df_all.columns or 'Tdec_pred' not in df_all.columns:
        return files
    common = (preferences, dv_min, tdec_min, df_feedback)
    if traj_mode == 'split':
        files += _plot_trajectory_figure(df_all, out_dir, stem + '_overall', *common,
                                         True, False, OVERALL_TITLE)
        files += _plot_trajectory_figure(df_all, out_dir, stem + '_feedback', *common,
                                         False, True, FEEDBACK_TITLE)
    elif traj_mode == 'combined':
        files += _plot_trajectory_figure(df_all, out_dir, stem, *common,
                                         True, True, COMBINED_TITLE)
    elif traj_mode == 'overall':
        files += _plot_trajectory_figure(df_all, out_dir, stem, *common,
                                         True, False, OVERALL_TITLE)
    elif traj_mode == 'feedback':
        files += _plot_trajectory_figure(df_all, out_dir, stem, *common,
                                         False, True, FEEDBACK_TITLE)
    else:
        raise ValueError("traj_mode must be one of: split, combined, overall, feedback")
    return files


def _plot_trajectory_figure(df_all, out_dir, stem, preferences, dv_min, tdec_min,
                            df_feedback, show_overall, show_feedback, suptitle):
    """Build one 3-panel figure; gates the overall vs feedback layers."""
    files = []
    prefs = preferences or (sorted(df_all['preference'].dropna().unique()) if 'preference' in df_all.columns else PANEL_LABELS)
    if not prefs:
        prefs = PANEL_LABELS
    if 'preference' in df_all.columns:
        df_all = df_all[df_all['preference'].isin(prefs)]
    if df_all.empty:
        return files
    n_pref = len(prefs)
    fig, axes = plt.subplots(1, n_pref, figsize=(4.2 * n_pref, 4.0), sharey=True)
    if n_pref == 1:
        axes = [axes]
    for ax, pref, letter in zip(axes, prefs, PANEL_LETTERS[:n_pref]):
        sub = df_all[df_all['preference'] == pref] if 'preference' in df_all.columns else df_all
        if sub.empty:
            ax.set_visible(False)
            continue
        rounds = sorted(sub['round'].dropna().unique())
        for r, mk, mc in zip(rounds, ROUND_MARKERS, ROUND_COLORS):
            d = sub[sub['round'] == r]
            ax.scatter(d['Dv_pred'], d['Tdec_pred'], s=14, marker=mk, color=mc, alpha=.75,
                       edgecolor='white', lw=.3, label=f'R{int(r)}')
        if show_overall:
            med = _round_medians(sub)
            if len(med):
                xs, ys = med['Dv'].to_numpy(float), med['Tdec'].to_numpy(float)
                ax.plot(xs, ys, '-', color='#111827', lw=1.7, alpha=.55,
                        zorder=4, label='Median trajectory')
                # Directional arrows between consecutive round medians.
                for i in range(len(xs) - 1):
                    ax.annotate(
                        '', xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
                        zorder=4.6,
                        arrowprops=dict(arrowstyle='-|>', color='#111827', lw=2.0,
                                        mutation_scale=15, shrinkA=14, shrinkB=14))
                nmed = len(med)
                for i in range(1, nmed - 1):
                    ax.plot(xs[i], ys[i], marker='o', ms=10,
                            color='#facc15', mec='black', mew=.8, zorder=5,
                            label='Round median' if i == 1 else None)
                ax.plot(xs[0], ys[0], marker='*', ms=21,
                        color=COLORS['green'], mec='black', mew=.8, zorder=6,
                        label='Start median (R1)')
                ax.plot(xs[-1], ys[-1], marker='*', ms=21,
                        color=COLORS['red'], mec='black', mew=.8, zorder=6,
                        label='Final median (R%d)' % nmed)
                # Round labels R1..Rn above each median point with white halo.
                import matplotlib.patheffects as pe
                for i in range(nmed):
                    ax.annotate('R%d' % (i + 1), xy=(xs[i], ys[i]),
                                xytext=(0, 11), textcoords='offset points',
                                ha='center', fontsize=8.5, fontweight='bold',
                                color='#111827', zorder=7,
                                path_effects=[pe.withStroke(linewidth=2.2,
                                                            foreground='white')])
        # Feedback top-N median (the molecules CAPR actually replaced into the
        # corpus). The overall median is the median of the ENTIRE candidate cloud,
        # which for online generators is dominated by the unguided bulk and
        # looks flat; this orange line shows the real CAPR-selected steering.
        if show_feedback and df_feedback is not None and 'preference' in df_feedback.columns:
            fsub = df_feedback[df_feedback['preference'] == pref]
            if len(fsub) and {'round', 'Dv_pred', 'Tdec_pred'}.issubset(fsub.columns):
                fmed = _round_medians(fsub)
                fxs, fys = fmed['Dv'].to_numpy(float), fmed['Tdec'].to_numpy(float)
                ax.plot(fxs, fys, '-', color='#ea580c', lw=2.2, alpha=.95,
                        zorder=8, label='Feedback top-N median')
                ax.scatter(fxs, fys, marker='P', s=72, color='#ea580c',
                           edgecolor='white', linewidth=.6, zorder=8.2)
                # Round labels R1..Rn just below each feedback marker (below, so they
                # never collide with the overall-median labels above in combined mode).
                import matplotlib.patheffects as pe
                for i in range(len(fxs)):
                    ax.annotate('R%d' % (i + 1), xy=(fxs[i], fys[i]),
                                xytext=(0, -13), textcoords='offset points',
                                ha='center', fontsize=8.5, fontweight='bold',
                                color='#ea580c', zorder=8.4,
                                path_effects=[pe.withStroke(linewidth=2.2,
                                                            foreground='white')])
        if tdec_min is not None:
            ax.axhline(tdec_min, ls='--', lw=1.0, color=COLORS['red'], alpha=.8)
            ax.text(0.985, 0.97, f'$T_{{dec}}$={tdec_min:g}', transform=ax.transAxes,
                    ha='right', va='top', fontsize=8, color=COLORS['red'])
        if dv_min is not None:
            ax.axvline(dv_min, ls='--', lw=1.0, color='#64748B', alpha=.8)
        ax.set_title(f'{letter}  {pref}', fontsize=11, loc='left')
        ax.set_xlabel('Predicted $D_V$ (m·s$^{-1}$)', fontsize=9)
        if ax is axes[0]:
            ax.set_ylabel('Predicted $T_{dec}$ (°C)', fontsize=9)
        _box(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles=handles, labels=labels, loc='lower center', ncol=min(len(handles), 6),
                   frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(suptitle, fontsize=12, y=0.99)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    files += _save(fig, out_dir, stem)
    return files


def plot_generator_benchmark(bench_df, out_dir, stem='generator_benchmark_roundwise'):
    """Round-wise validity / uniqueness / novelty / IntDiv1 lines per preference.

    Uses the unbiased `raw_generated` rows when present.
    """
    files = []
    if bench_df is None or bench_df.empty:
        return files
    if 'set' in bench_df.columns and (bench_df['set'] == 'raw_generated').any():
        bench_df = bench_df[bench_df['set'] == 'raw_generated']
    cols = [c for c in ['validity', 'uniqueness', 'novelty', 'int_div1', 'int_div2', 'scaffold_diversity'] if c in bench_df.columns]
    if not cols:
        return files
    prefs = sorted(bench_df['preference'].dropna().unique()) if 'preference' in bench_df.columns else [None]
    n_pref = len(prefs)
    fig, axes = plt.subplots(1, n_pref, figsize=(4.4 * n_pref, 3.6), sharey=True)
    if n_pref == 1:
        axes = [axes]
    for ax, pref in zip(axes, prefs):
        sub = bench_df[bench_df['preference'] == pref] if pref is not None else bench_df
        sub = sub.sort_values('round')
        for col, color in zip(cols, [COLORS['green'], COLORS['blue'], COLORS['orange'], COLORS['purple'], COLORS['cyan'], COLORS['red']]):
            ax.plot(sub['round'], sub[col], marker='o', lw=1.8, color=color, label=col.replace('_', ' '))
        ax.set_xlabel('AL round', fontsize=9)
        ax.set_ylim(-0.03, 1.08)
        ax.set_title(str(pref) if pref is not None else 'all', fontsize=10)
        if ax is axes[0]:
            ax.set_ylabel('Fraction', fontsize=9)
        _box(ax)
        ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle('Round-wise generative quality (all raw generated samples)', fontsize=12, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    files += _save(fig, out_dir, stem)
    return files


# --------------------------------------------------------------------------- #
# Multi-seed aggregated figures (mean +/- std)
# --------------------------------------------------------------------------- #
def plot_aggregated_trajectory(rmed, out_dir, g, dv_min=7500.0, tdec_min=212.0,
                               fmed=None):
    """3-panel median trajectories over seeds: faint per-seed lines, bold mean
    with error bars on both Dv and Tdec. `fmed` adds the feedback top-N medians
    (orange) so CAPR-selected steering is shown separately from the cloud median."""
    files = []
    n_seeds = int(rmed["seed"].nunique()) if "seed" in rmed.columns else 1
    seed_label = "single-seed preview" if n_seeds == 1 else f"{n_seeds} seeds; mean ± SD"
    if 'preference' in rmed.columns:
        present = list(rmed['preference'].dropna().unique())
        prefs_present = [p for p in PANEL_LABELS if p in present] + \
                        [p for p in sorted(present) if p not in PANEL_LABELS]
    else:
        prefs_present = PANEL_LABELS
    n_pref = len(prefs_present)
    fig, axes = plt.subplots(1, n_pref, figsize=(4.2 * n_pref, 4.0), sharey=True)
    if n_pref == 1:
        axes = [axes]
    for ax, pref in zip(axes, prefs_present):
        sub = rmed[rmed['preference'] == pref] if 'preference' in rmed.columns else rmed
        rounds = sorted(sub['round'].unique())
        for s, gdf in sub.groupby('seed'):
            gdf = gdf.sort_values('round')
            ax.plot(gdf['Dv'], gdf['Tdec'], '-', color='#94a3b8', lw=.9, alpha=.7)
        m = sub.groupby('round').agg(Dv=('Dv', 'mean'), Tdec=('Tdec', 'mean'),
                                     Dv_s=('Dv', 'std'), Tdec_s=('Tdec', 'std')).reindex(rounds)
        ax.errorbar(m['Dv'], m['Tdec'], xerr=m['Dv_s'].fillna(0), yerr=m['Tdec_s'].fillna(0),
                    fmt='-o', color='#111827', lw=1.8, ms=4, capsize=2, ecolor='#64748b',
                    label='Cloud median (all candidates)')
        if fmed is not None and len(fmed) and 'preference' in fmed.columns:
            fsub = fmed[fmed['preference'] == pref] if 'preference' in fmed.columns else fmed
            frounds = sorted(fsub['round'].unique())
            if len(fsub):
                fm = fsub.groupby('round').agg(
                    Dv=('Dv', 'mean'), Tdec=('Tdec', 'mean'),
                    Dv_s=('Dv', 'std'), Tdec_s=('Tdec', 'std')).reindex(frounds)
                ax.errorbar(fm['Dv'], fm['Tdec'],
                            xerr=fm['Dv_s'].fillna(0), yerr=fm['Tdec_s'].fillna(0),
                            fmt='-P', color='#ea580c', lw=2.0, ms=7, capsize=2,
                            ecolor='#fdba74', label='Feedback top-N median')
        if tdec_min is not None:
            ax.axhline(tdec_min, ls='--', lw=1.0, color=COLORS['red'], alpha=.8)
        if dv_min is not None:
            ax.axvline(dv_min, ls='--', lw=1.0, color='#64748B', alpha=.8)
        ax.set_title(str(pref), fontsize=11, loc='left')
        ax.set_xlabel('Predicted $D_V$ (m·s$^{-1}$)', fontsize=9)
        if ax is axes[0]:
            ax.set_ylabel('Predicted $T_{dec}$ (°C)', fontsize=9)
        _box(ax)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f'{gtitle(g)}: {seed_label} median trajectories', fontsize=12, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    files += _save(fig, out_dir, stem=f'{g}_aggregated_trajectories')
    return files


def plot_aggregated_benchmark(bdf, out_dir, g):
    """3-panel benchmark over seeds: mean lines with std bands (raw samples)."""
    files = []
    n_seeds = int(bdf["seed"].nunique()) if "seed" in bdf.columns else 1
    seed_label = "single-seed preview" if n_seeds == 1 else f"{n_seeds} seeds; mean ± SD"
    if 'set' in bdf.columns and (bdf['set'] == 'raw_generated').any():
        bdf = bdf[bdf['set'] == 'raw_generated']
    cols = [c for c in ['validity', 'uniqueness', 'novelty', 'int_div1', 'int_div2', 'scaffold_diversity'] if c in bdf.columns]
    prefs = sorted(bdf['preference'].dropna().unique())
    n_pref = len(prefs)
    fig, axes = plt.subplots(1, n_pref, figsize=(4.4 * n_pref, 3.6), sharey=True)
    if n_pref == 1:
        axes = [axes]
    for ax, pref in zip(axes, prefs):
        sub = bdf[bdf['preference'] == pref]
        m = sub.groupby('round')[cols].agg(['mean', 'std'])
        rounds = m.index
        for col, color in zip(cols, [COLORS['green'], COLORS['blue'], COLORS['orange'], COLORS['purple'], COLORS['cyan'], COLORS['red']]):
            mean = m[(col, 'mean')].to_numpy()
            std = m[(col, 'std')].fillna(0).to_numpy()
            ax.plot(rounds, mean, marker='o', lw=1.8, color=color, label=col.replace('_', ' '))
            ax.fill_between(rounds, mean - std, mean + std, color=color, alpha=.15)
        ax.set_xlabel('AL round', fontsize=9)
        ax.set_ylim(-0.03, 1.08)
        ax.set_title(str(pref), fontsize=10)
        if ax is axes[0]:
            ax.set_ylabel('Fraction', fontsize=9)
        _box(ax)
        ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle(f'{gtitle(g)}: {seed_label} generative quality', fontsize=12, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    files += _save(fig, out_dir, stem=f'{g}_aggregated_benchmark')
    return files
