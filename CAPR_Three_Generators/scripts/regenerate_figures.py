"""Regenerate trajectory / benchmark figures from saved round CSVs.

Use this after a plotting-code upgrade without rerunning generation:

    python scripts/regenerate_figures.py --results-dir paper_results
    python scripts/regenerate_figures.py --results-dir capr_al_results --generator transformer

Layouts supported (single-seed and multi-seed):
    <results>/<gen>/<pref>/all_rounds_capr_ranked.csv
    <results>/<gen>/seed_<s>/<pref>/all_rounds_capr_ranked.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.plotting.figures import (
    plot_generator_trajectory, plot_generator_benchmark,
    plot_aggregated_trajectory)

PREFS = ["Dv", "Balanced", "Tdec"]


def _generator_name(gd: Path) -> str:
    return gd.parent.name if gd.name.startswith("seed_") else gd.name


def _redraw_one(gd: Path, stem_prefix: str, dv_min, tdec_min) -> list[str]:
    made = []
    ranked_parts, feedback_parts, bench_parts = [], [], []
    for pref in PREFS:
        pdir = gd / pref
        if not pdir.is_dir():
            continue
        rf = pdir / "all_rounds_capr_ranked.csv"
        if rf.exists():
            d = pd.read_csv(rf)
            d["preference"] = d.get("preference", pref)
            ranked_parts.append(d)
        fpath = pdir / "all_rounds_feedback_selected.csv"
        if fpath.exists():
            fdf = pd.read_csv(fpath)
            if "preference" not in fdf.columns:
                fdf["preference"] = pref
            feedback_parts.append(fdf)
        bf = pdir / "roundwise_benchmark.csv"
        if bf.exists():
            bench_parts.append(pd.read_csv(bf))
    fig_dir = gd / "figures"
    if ranked_parts:
        ranked = pd.concat(ranked_parts, ignore_index=True)
        feedback = pd.concat(feedback_parts, ignore_index=True) if feedback_parts else None
        made += plot_generator_trajectory(
            ranked, fig_dir,
            stem=f"{stem_prefix}_capr_generation_trajectories",
            preferences=PREFS, dv_min=dv_min, tdec_min=tdec_min,
            df_feedback=feedback)
    if bench_parts:
        bench = pd.concat(bench_parts, ignore_index=True)
        made += plot_generator_benchmark(
            bench, fig_dir,
            stem=f"{stem_prefix}_generator_benchmark_roundwise")
    return made


def _redraw_aggregated(gen_dir: Path, dv_min, tdec_min) -> list[str]:
    """Rebuild the multi-seed aggregated trajectory (cloud + feedback medians)
    from per-seed CSVs, writing into <gen>/aggregated/."""
    seed_dirs = sorted([p for p in gen_dir.glob("seed_*") if p.is_dir()])
    if not seed_dirs:
        return []
    ranked_parts, feedback_parts = [], []
    for sd in seed_dirs:
        seed = sd.name.replace("seed_", "")
        for pref in PREFS:
            pdir = sd / pref
            rp = pdir / "all_rounds_capr_ranked.csv"
            if rp.exists():
                r = pd.read_csv(rp)
                if len(r):
                    med = r.groupby("round").agg(
                        Dv=("Dv_pred", "median"), Tdec=("Tdec_pred", "median")).reset_index()
                    med["seed"] = seed
                    med["preference"] = pref
                    ranked_parts.append(med)
            fp = pdir / "all_rounds_feedback_selected.csv"
            if fp.exists():
                f = pd.read_csv(fp)
                if len(f):
                    fmed = f.groupby("round").agg(
                        Dv=("Dv_pred", "median"), Tdec=("Tdec_pred", "median")).reset_index()
                    fmed["seed"] = seed
                    fmed["preference"] = pref
                    feedback_parts.append(fmed)
    if not ranked_parts:
        return []
    rmed = pd.concat(ranked_parts, ignore_index=True)
    fmed = pd.concat(feedback_parts, ignore_index=True) if feedback_parts else None
    agg = gen_dir / "aggregated"
    agg.mkdir(parents=True, exist_ok=True)
    return plot_aggregated_trajectory(
        rmed, agg, gen_dir.name,
        dv_min=dv_min, tdec_min=tdec_min, fmed=fmed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--generator", default=None,
                    help="only redraw this generator (default: all found)")
    ap.add_argument("--dv-min", type=float, default=None)
    ap.add_argument("--tdec-min", type=float, default=None)
    args = ap.parse_args()

    root = Path(args.results_dir)
    if not root.is_dir():
        raise SystemExit(f"not a directory: {root}")

    # A "run dir" holds per-preference subfolders (generator dir or seed dir);
    # CSV lives at <run_dir>/<pref>/all_rounds_capr_ranked.csv -> two levels up.
    run_dirs = sorted({p.parent.parent for p in root.rglob("all_rounds_capr_ranked.csv")})
    n = 0
    for gd in run_dirs:
        gen = _generator_name(gd)
        if args.generator and gen != args.generator:
            continue
        stem = gen if gd.name.startswith("seed_") else gen
        made = _redraw_one(gd, stem, args.dv_min, args.tdec_min)
        if made:
            print(f"[fig] {gd.relative_to(root)} -> {len(made)} files")
            n += len(made)
    # Multi-seed aggregated trajectories (cloud + feedback medians, mean±std).
    gen_roots = sorted({gd.parent for gd in run_dirs if gd.name.startswith("seed_")})
    for gen_dir in gen_roots:
        if args.generator and gen_dir.name != args.generator:
            continue
        made = _redraw_aggregated(gen_dir, args.dv_min, args.tdec_min)
        if made:
            print(f"[fig-agg] {gen_dir.relative_to(root)}/aggregated -> {len(made)} files")
            n += len(made)
    print(f"done, {n} figure files written under {root}")


if __name__ == "__main__":
    main()
