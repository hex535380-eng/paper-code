"""Iterative three-preference x multi-round CAPR active learning over generators.

Every generator runs, for each of the three preferences (Dv / Balanced / Tdec),
`--rounds` (default 6) rounds of:
    generate raw attempts -> predict Dv/Tdec with the exported TabPFN bundles
    -> optionally apply explicit property thresholds (no AD gate)
    -> jointly rank incumbents and new candidates on a common round scale
    -> replace only those incumbents outranked by selected new candidates.

Features:
  * --seeds "42,123,2024" repeats runs and aggregates mean +/- std with
    error-bar figures;
  * ablation flags --no-capr / --no-feedback / --feedback-fraction /
    --no-pretrain;
  * the pretrain cache is built once and optionally persisted to disk
    (--cache-dir) so later runs skip pretraining.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_smiles, seed_all, canonical_nostereo
from .capr_al import (
    PREFERENCES, run_all_preferences, DEFAULT_DV_MIN, DEFAULT_TDEC_MIN, DEFAULT_ROUNDS,
)
from .generators import make_generator
from .neural import build_pretrain_cache, save_pretrain_cache, load_pretrain_cache
from .benchmark import benchmark_track

ROOT = Path(__file__).resolve().parents[1]
ALL_GENERATORS = ["rnn", "transformer", "vae"]
DEFAULT_PRETRAIN_CSV = ROOT / "external/RNN_generation/data/guacamol_train.csv"


def _load_pretrain(args):
    if not args.pretrain_size or args.pretrain_size <= 0 or args.no_pretrain:
        return None
    raw = load_smiles(args.pretrain_csv)
    if len(raw) > args.pretrain_size:
        import random
        random.seed(args.seed)
        return random.sample(raw, args.pretrain_size)
    return raw


def _get_cache(g, args, pretrain_smiles, initial):
    """Build or load sequence-model pretraining weights for VAE/Transformer.

    RNN uses the existing RNN_generation checkpoint via its dedicated adapter.
    """
    neural_kinds = ("transformer", "vae")

    if g not in neural_kinds or pretrain_smiles is None:
        return None
    import time as _time
    cache_dir = Path(args.cache_dir)
    disk = cache_dir / f"{g}_n{len(pretrain_smiles)}_ep{args.pretrain_epochs}.pt"
    if disk.exists():
        print(f"[pretrain-once] loading {g} cache from {disk}", flush=True)
        stored = load_pretrain_cache(disk, device=args.device)
        # Changing the domain corpus must not silently delete unseen tokens.
        missing = sorted(set(''.join(initial)) - set(stored['chars']))
        if missing:
            raise ValueError(
                f'Pretrained {g} vocabulary lacks fine-tuning characters: {missing}. '
                'Do not reuse this cache without addressing vocabulary compatibility.'
            )
        cfg = stored['cfg']
        expected_layers = args.layers if args.layers is not None else (6 if g == 'transformer' else 1)
        expected_dim = args.dim if args.dim is not None else 256
        checks = {'kind': stored['kind'] == g,
                  'layers': int(cfg.layers) == int(expected_layers),
                  'dim': int(cfg.dim) == int(expected_dim),
                  'maxlen': int(cfg.maxlen) == int(args.maxlen)}
        if g == 'transformer':
            checks['heads'] = int(cfg.heads) == int(args.heads if args.heads is not None else 8)
        if not all(checks.values()):
            raise ValueError(f'Pretraining cache {disk} incompatible with run settings: {checks}')
        return stored
    if args.require_pretrained_cache:
        raise FileNotFoundError(
            f'Existing pretrained {g} cache not found: {disk}. '
            'Copy the matching .pt cache here; this run forbids retraining.'
        )
    print(f"[pretrain-once] building {g} cache on {len(pretrain_smiles)} SMILES "
          f"for {args.pretrain_epochs} epochs ...", flush=True)
    t0 = _time.time()
    cache = build_pretrain_cache(
        g, pretrain_smiles, initial, args.maxlen, args.batch, args.device, args.seed,
        args.pretrain_epochs, layers=args.layers, dim=args.dim, heads=args.heads,
        lr=1e-3, warmup_steps=100,
    )
    print(f"[pretrain-once] cache ready in {_time.time() - t0:.1f}s", flush=True)
    if args.cache_dir:
        save_pretrain_cache(cache, disk)
        print(f"[pretrain-once] persisted to {disk}", flush=True)
    return cache


def _write_track(gd: Path, g: str, tracks: dict, initial, args, pretrain_reference=None):
    gd.mkdir(parents=True, exist_ok=True)
    bench_parts = []
    for pref in PREFERENCES:
        tr = tracks[pref]
        pd_ = gd / pref
        pd_.mkdir(parents=True, exist_ok=True)
        tr["metrics"].to_csv(pd_ / "roundwise_metrics.csv", index=False, encoding="utf-8-sig")
        if len(tr["ranked_all"]):
            tr["ranked_all"].to_csv(pd_ / "all_rounds_capr_ranked.csv", index=False, encoding="utf-8-sig")
        if len(tr["replacement_eligible_all"]):
            tr["replacement_eligible_all"].to_csv(pd_ / "all_rounds_replacement_eligible.csv", index=False, encoding="utf-8-sig")
        if len(tr["feedback_all"]):
            tr["feedback_all"].to_csv(pd_ / "all_rounds_feedback_selected.csv", index=False, encoding="utf-8-sig")
        if len(tr["predicted_all"]):
            tr["predicted_all"].to_csv(pd_ / "all_rounds_predictions.csv", index=False, encoding="utf-8-sig")
        if len(tr["raw_all"]):
            tr["raw_all"].to_csv(pd_ / "all_rounds_raw_attempts.csv", index=False, encoding="utf-8-sig")
        (pd_ / "track_summary.json").write_text(json.dumps(
            {"preference": pref, "rounds": tr["rounds"],
             "final_corpus_size": tr["final_corpus_size"]},
            indent=2, ensure_ascii=False), encoding="utf-8")
        bench = benchmark_track(
            raw_all=tr["raw_all"], ranked_all=tr["ranked_all"],
            feedback_all=tr["feedback_all"], train_smiles=initial,
            pretraining_smiles=pretrain_reference or [],
        )
        if len(bench):
            bench["preference"] = pref
            bench.to_csv(pd_ / "roundwise_benchmark.csv", index=False, encoding="utf-8-sig")
            bench_parts.append(bench)

    fig_dir = gd / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    from src.plotting.figures import plot_generator_trajectory, plot_generator_benchmark
    ranked_all = pd.concat(
        [tracks[pr]["ranked_all"] for pr in PREFERENCES], ignore_index=True
    ) if any(len(tracks[pr]["ranked_all"]) for pr in PREFERENCES) else pd.DataFrame()
    feedback_all = pd.concat(
        [tracks[pr]["feedback_all"] for pr in PREFERENCES], ignore_index=True
    ) if any(len(tracks[pr]["feedback_all"]) for pr in PREFERENCES) else pd.DataFrame()
    if len(ranked_all):
        plot_generator_trajectory(
            ranked_all, fig_dir, stem=f"{g}_capr_generation_trajectories",
            preferences=PREFERENCES, dv_min=args.dv_min, tdec_min=args.td_min,
            df_feedback=feedback_all if len(feedback_all) else None,
        )
    if bench_parts:
        bench_df = pd.concat(bench_parts, ignore_index=True)
        bench_df.to_csv(gd / "roundwise_benchmark_all_preferences.csv",
                        index=False, encoding="utf-8-sig")
        plot_generator_benchmark(bench_df, fig_dir,
                                 stem=f"{g}_generator_benchmark_roundwise")
    rows = [tracks[pr]["metrics"] for pr in PREFERENCES if len(tracks[pr]["metrics"])]
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(
            gd / "roundwise_metrics_all_preferences.csv", index=False, encoding="utf-8-sig")
    return bench_parts


def _manifest(gd: Path, g: str, args, tracks, pretrain_n):
    best = {}
    for pref in PREFERENCES:
        m = tracks[pref]["metrics"]
        if len(m):
            best[f"{pref}_best_round_ranked"] = int(m["ranked"].max())
            top = m[m["ranked"] > 0]
            best[f"{pref}_best_hypervolume"] = float(m["hypervolume"].max()) if m["hypervolume"].notna().any() else None
            best[f"{pref}_best_top10_mean_Dv"] = float(top["top10_mean_Dv"].max()) if len(top) else None
            best[f"{pref}_best_top10_mean_Tdec"] = float(top["top10_mean_Tdec"].max()) if len(top) else None
    rec = {"generator": g, "rounds": args.rounds, "dv_min": args.dv_min,
           "td_min": args.td_min, "preferences": PREFERENCES,
           "pretrain_size": pretrain_n, **best}
    (gd / "manifest.json").write_text(
        json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return rec


def _aggregate(gd: Path, g: str, args):
    """Incrementally aggregate every completed seed directory.

    A seed is written to disk before aggregation. This makes a completed
    generator/seed immediately inspectable and prevents a later seed run from
    overwriting an earlier one.
    """
    agg = gd / "aggregated"
    agg.mkdir(parents=True, exist_ok=True)
    seed_dirs = sorted(
        [p for p in gd.glob("seed_*") if p.is_dir()],
        key=lambda p: int(p.name.split("_", 1)[1])
    )
    seeds = [int(p.name.split("_", 1)[1]) for p in seed_dirs]
    metric_frames, bench_frames, ranked_medians = [], [], []
    feedback_medians = []
    for s, sd in zip(seeds, seed_dirs):
        for pref in PREFERENCES:
            mp = sd / pref / "roundwise_metrics.csv"
            bp = sd / pref / "roundwise_benchmark.csv"
            rp = sd / pref / "all_rounds_capr_ranked.csv"
            fp = sd / pref / "all_rounds_feedback_selected.csv"
            if mp.exists():
                m = pd.read_csv(mp); m["seed"] = s; metric_frames.append(m)
            if bp.exists():
                b = pd.read_csv(bp); b["seed"] = s; bench_frames.append(b)
            if rp.exists():
                r = pd.read_csv(rp)
                if len(r):
                    med = r.groupby("round").agg(
                        Dv=("Dv_pred", "median"), Tdec=("Tdec_pred", "median")).reset_index()
                    med["seed"] = s
                    med["preference"] = pref
                    ranked_medians.append(med)
            if fp.exists():
                f = pd.read_csv(fp)
                if len(f):
                    fmed = f.groupby("round").agg(
                        Dv=("Dv_pred", "median"), Tdec=("Tdec_pred", "median")).reset_index()
                    fmed["seed"] = s
                    fmed["preference"] = pref
                    feedback_medians.append(fmed)
    summaries = []
    if metric_frames:
        mdf = pd.concat(metric_frames)
        numeric = [c for c in mdf.columns if c not in ("preference", "seed")
                   and pd.api.types.is_numeric_dtype(mdf[c])]
        for pref, gdf in mdf.groupby("preference"):
            t = gdf.groupby("round")[numeric].agg(["mean", "std"]).reset_index()
            t.to_csv(agg / f"roundwise_metrics_{pref}_agg.csv", index=False, encoding="utf-8-sig")
            last = gdf[gdf["round"] == gdf["round"].max()]
            summaries.append({
                "preference": pref,
                "ranked_mean": float(last["ranked"].mean()),
                "ranked_std": float(last["ranked"].std()),
                "hypervolume_mean": float(last["hypervolume"].mean()) if last["hypervolume"].notna().any() else None,
                "hypervolume_std": float(last["hypervolume"].std()),
            })
    if bench_frames:
        bdf = pd.concat(bench_frames)
        bdf = bdf[bdf["set"] == "raw_generated"] if "set" in bdf.columns else bdf
        for pref, gdf in bdf.groupby("preference"):
            t = gdf.sort_values("round").groupby("round")[
                ["validity", "uniqueness", "novelty", "novelty_pretraining", "novelty_union", "int_div1", "int_div2", "scaffold_diversity"]].agg(["mean", "std"]).reset_index()
            t.to_csv(agg / f"benchmark_{pref}_agg.csv", index=False, encoding="utf-8-sig")
    # Aggregated figures with error bands.
    from src.plotting.figures import plot_aggregated_trajectory, plot_aggregated_benchmark
    if ranked_medians:
        rmed = pd.concat(ranked_medians, ignore_index=True)
        fmed = pd.concat(feedback_medians, ignore_index=True) if feedback_medians else None
        plot_aggregated_trajectory(rmed, agg, g,
                                   dv_min=args.dv_min, tdec_min=args.td_min, fmed=fmed)
    if bench_frames:
        plot_aggregated_benchmark(pd.concat(bench_frames), agg, g)
    pd.DataFrame(summaries).to_csv(agg / "aggregated_summary.csv",
                                   index=False, encoding="utf-8-sig")
    print(f"[aggregate] wrote tables/figures to {agg}", flush=True)


def _collect_table(gd: Path, filename: str):
    """Handle both single-seed (gd/filename) and multi-seed layouts."""
    direct = gd / filename
    if direct.exists():
        df = pd.read_csv(direct)
        df["seed"] = ""
        return df
    parts = []
    for sd in sorted(gd.glob("seed_*")):
        f = sd / filename
        if f.exists():
            df = pd.read_csv(f)
            df["seed"] = sd.name.replace("seed_", "")
            parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _build_master_tables(out: Path, gs=None):
    """Cross-generator master tables from all generator folders completed so far."""
    metric_parts, bench_parts = [], []
    available = [g for g in ALL_GENERATORS if (out / g).is_dir()]
    for g in available:
        gd = out / g
        if not gd.exists():
            continue
        m = _collect_table(gd, "roundwise_metrics_all_preferences.csv")
        if len(m):
            m.insert(0, "generator", g)
            metric_parts.append(m)
        b = _collect_table(gd, "roundwise_benchmark_all_preferences.csv")
        if len(b):
            b.insert(0, "generator", g)
            bench_parts.append(b)
    if metric_parts:
        metrics = pd.concat(metric_parts, ignore_index=True)
        metrics.to_csv(out / "master_metrics_comparison.csv", index=False, encoding="utf-8-sig")
        # Final-round pivot: one row per generator x preference (mean over seeds).
        last_round = int(metrics["round"].max())
        cols = ["generator", "preference", "ranked", "feedback_selected", "replaced",
                "hypervolume", "top10_mean_Dv", "top10_mean_Tdec",
                "mean_Dv", "mean_Tdec"]
        cols = [c for c in cols if c in metrics.columns]
        fin_cols = [c for c in cols if c in metrics.columns]
        if "seed" in metrics.columns:
            fin_cols = list(dict.fromkeys(fin_cols + ["seed"]))
        fin = metrics[metrics["round"] == last_round][fin_cols].copy()
        if "seed" in fin.columns and fin["seed"].astype(str).str.len().gt(0).any():
            keys = ["generator", "preference"]
            numeric = [c for c in fin.columns if c not in keys + ["seed"] and pd.api.types.is_numeric_dtype(fin[c])]
            agg = fin.groupby(keys)[numeric].agg(["mean", "std"]).reset_index()
            agg.columns = ["_".join(str(x) for x in col if str(x)) if isinstance(col, tuple) else str(col) for col in agg.columns]
            fin = agg
        fin.to_csv(out / "master_final_round_comparison.csv", index=False, encoding="utf-8-sig")
        print(f"[master] wrote master_metrics_comparison.csv ({len(metrics)} rows) and "
              f"master_final_round_comparison.csv", flush=True)
    if bench_parts:
        bench = pd.concat(bench_parts, ignore_index=True)
        bench.to_csv(out / "master_benchmark_comparison.csv", index=False, encoding="utf-8-sig")
        print(f"[master] wrote master_benchmark_comparison.csv ({len(bench)} rows)", flush=True)


def main():
    p = argparse.ArgumentParser(
        description="Iterative three-preference CAPR active learning (Dv/Tdec).")
    p.add_argument("--generator", choices=ALL_GENERATORS + ["all"], required=True)
    p.add_argument("--train-csv", default=str(ROOT / "external/RNN_generation/data/emsmiles.csv"))
    p.add_argument("--rnn-csv")
    p.add_argument("--models-dir", default=str(ROOT / "models/property_models"))
    p.add_argument("--output-dir", default=str(ROOT / "capr_al_results"))
    p.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    p.add_argument("--samples", type=int, default=10000,
                   help="Candidates generated per generator per preference per round (default 10000).")
    p.add_argument("--dv-min", type=float, default=DEFAULT_DV_MIN,
                   help="Optional hard Dv threshold; default: no constraint.")
    p.add_argument("--td-min", type=float, default=DEFAULT_TDEC_MIN,
                   help="Optional hard Tdec threshold; default: no constraint.")
    p.add_argument("--feedback-fraction", type=float, default=0.5,
                   help="Maximum fraction of the corpus eligible for replacement each round; only candidates above the incumbent boundary are inserted.")
    # ablation switches
    p.add_argument("--no-capr", action="store_true", help="Ablation: random new-candidate feedback.")
    p.add_argument("--no-feedback", action="store_true", help="Ablation: never update the corpus.")
    p.add_argument("--no-pretrain", action="store_true", help="Ablation: skip GuacaMol pretraining.")
    # neural
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--ft-lr", type=float, default=2e-4,
                   help="Learning rate for in-domain fine-tuning (lower than pretrain lr)")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--maxlen", type=int, default=120)
    p.add_argument("--device", default="cpu")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", default=None, help="Comma list, e.g. 42,123,2024")
    p.add_argument("--layers", type=int, default=None)
    p.add_argument("--dim", type=int, default=None)
    p.add_argument("--heads", type=int, default=None)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--kl-beta-max", type=float, default=1.0)
    p.add_argument("--kl-anneal-epochs", type=int, default=10)
    p.add_argument("--pretrain-csv", default=str(DEFAULT_PRETRAIN_CSV))
    p.add_argument("--pretrain-size", type=int, default=0)
    p.add_argument("--pretrain-epochs", type=int, default=3)
    p.add_argument("--cache-dir", default=str(ROOT / "cache"))
    p.add_argument("--require-pretrained-cache", action="store_true",
                   help="Reuse existing VAE/Transformer pretraining cache; error if missing rather than retrain.")
    args = p.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [args.seed]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    gs = ALL_GENERATORS if args.generator == "all" else [args.generator]
    summary_rows = []

    for g in gs:
        initial_csv = args.rnn_csv if (g == "rnn" and args.rnn_csv) else args.train_csv
        initial = list(dict.fromkeys(
            c for s in load_smiles(initial_csv) if (c := canonical_nostereo(s))))
        if len(initial) < 2:
            summary_rows.append({"generator": g, "error": "<2 valid SMILES"})
            continue

        gd = out / g
        for seed in seeds:
            args.seed = seed
            seed_all(seed)
            pretrain_smiles = _load_pretrain(args)
            if pretrain_smiles is not None:
                print(f"[pretrain] seed={seed} using {len(pretrain_smiles)} SMILES", flush=True)
            cache = _get_cache(g, args, pretrain_smiles, initial)
            common_gen_kwargs = dict(
                epochs=args.epochs, batch=args.batch, maxlen=args.maxlen,
                device=args.device, temperature=args.temperature, seed=seed,
                layers=args.layers, dim=args.dim, heads=args.heads, top_k=args.top_k,
                kl_beta_max=args.kl_beta_max, kl_anneal_epochs=args.kl_anneal_epochs,
                pretrain_smiles=pretrain_smiles, pretrain_epochs=args.pretrain_epochs,
                cache=cache, ft_lr=args.ft_lr,
            )
            gen = make_generator(g, args.models_dir, **common_gen_kwargs)
            tracks = run_all_preferences(
                initial, gen, args.models_dir, rounds=args.rounds, sample_n=args.samples,
                dv_min=args.dv_min, tdec_min=args.td_min,
                feedback_fraction=args.feedback_fraction,
                use_capr=not args.no_capr, update_corpus=not args.no_feedback, seed=seed,
            )
            # Always isolate a seed in its own directory, even when a single
            # seed is requested. Subsequent invocations can safely append
            # seed_123 / seed_2024 without overwriting seed_42.
            target_gd = gd / f"seed_{seed}"
            pretrain_reference = pretrain_smiles
            _write_track(target_gd, g, tracks, initial, args, pretrain_reference)
            rec = _manifest(target_gd, g, args, tracks,
                            len(pretrain_smiles) if pretrain_smiles else 0)

            # Refresh mean/std tables and figures immediately after each seed.
            _aggregate(gd, g, args)
            if len(seeds) == 1:
                summary_rows.append(rec)

        if len(seeds) > 1:
            agg_sum = pd.read_csv(gd / "aggregated" / "aggregated_summary.csv")
            for _, row in agg_sum.iterrows():
                summary_rows.append({
                    "generator": g, "preference": row["preference"],
                    "ranked_mean": row["ranked_mean"], "ranked_std": row["ranked_std"],
                    "hypervolume_mean": row["hypervolume_mean"],
                    "hypervolume_std": row["hypervolume_std"],
                })

    pd.DataFrame(summary_rows).to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    _build_master_tables(out, gs)
    print(json.dumps(summary_rows, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
