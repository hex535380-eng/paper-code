from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from .core import ensure_dir, norm01, pareto_mask_raw_scan

PALETTE = {
    "black": "#111827",
    "grey0": "#FAFAF8",
    "grey1": "#F0F2F4",
    "grey2": "#DDE3E8",
    "grey3": "#9AA7B2",
    "grey4": "#596575",
    "blue": "#2563EB",
    "blue_dark": "#1E40AF",
    "green": "#059669",
    "green_dark": "#047857",
    "orange": "#EA7A2A",
    "orange_dark": "#C05621",
    "gold": "#D6A21D",
    "red": "#C84A4A",
    "purple": "#7C3AED",
}
CLASS_COLORS = [PALETTE["blue"], PALETTE["green"], PALETTE["orange"]]
CMAP_SOFT = LinearSegmentedColormap.from_list("capr_soft", ["#FBFBF8", "#E8F2F3", "#CFE8DA", "#F0D39B", "#E6804F"])
CMAP_MATRIX = LinearSegmentedColormap.from_list("capr_matrix", ["#FBFBF8", "#E8F3F8", "#D9ECE5", "#9AC9B7", "#4F8B78"])


def apply_style(figsize=(7.0, 5.0), font_scale=1.0):
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.6 * font_scale,
        "axes.labelsize": 9.4 * font_scale,
        "axes.titlesize": 9.5 * font_scale,
        "xtick.labelsize": 8.0 * font_scale,
        "ytick.labelsize": 8.0 * font_scale,
        "legend.fontsize": 7.4 * font_scale,
        "axes.linewidth": 0.9,
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "text.color": "black",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    })


def boxed_axis(ax, x_ticks=4, y_ticks=4, grid=True):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.9)
        sp.set_color("black")
    ax.tick_params(axis="both", which="both", direction="in", length=3.2, width=0.8, top=False, right=False)
    if x_ticks is not None:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=x_ticks))
    if y_ticks is not None:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=y_ticks))
    if grid:
        ax.grid(True, ls="--", lw=0.38, alpha=0.16, zorder=0)
    else:
        ax.grid(False)


def save_fig(fig, out_dir: Path, stem: str, tight=True) -> List[str]:
    ensure_dir(out_dir)
    rel = []
    for ext in ["png", "pdf", "svg", "tiff"]:
        path = out_dir / f"{stem}.{ext}"
        kwargs = {"dpi": 600}
        if tight:
            kwargs.update({"bbox_inches": "tight", "pad_inches": 0.035})
        fig.savefig(path, **kwargs)
        rel.append(path.name)
    plt.close(fig)
    return rel


def labels_and_colors(config: Dict[str, Any]):
    order = [config["preference_labels"]["low"], config["preference_labels"]["middle"], config["preference_labels"]["high"]]
    display = config.get("preference_display", {x: x for x in order})
    colors = {lab: CLASS_COLORS[i] for i, lab in enumerate(order)}
    return order, display, colors


def nice_lim(x, pad=0.06):
    arr = pd.to_numeric(pd.Series(x), errors="coerce").astype(float).to_numpy()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (0, 1)
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    if hi <= lo:
        return (lo - 1, hi + 1)
    d = hi - lo
    return (lo - pad * d, hi + pad * d)


def plot_constraint_overview(result: Dict[str, Any], config: Dict[str, Any], out_dir: Path) -> List[str]:
    apply_style(font_scale=1.05)
    data = result["data"]
    main = config["main_objective"]["column"]
    constraints = config.get("constraints", [])
    fig_files = []
    if len(constraints) >= 2:
        c1, c2 = constraints[0]["column"], constraints[1]["column"]
        fig = plt.figure(figsize=(7.2, 5.2))
        ax = fig.add_subplot(111, projection="3d")
        colors = np.where(data["feasible"], PALETTE["green"], PALETTE["red"])
        sizes = np.where(data["feasible"], 34, 12)
        ax.scatter(data[c1], data[c2], data[main], c=colors, s=sizes, alpha=np.where(data["feasible"], 0.85, 0.25), edgecolors="white", linewidths=0.2, depthshade=False)
        ax.set_xlabel(constraints[0].get("label", c1), labelpad=4)
        ax.set_ylabel(constraints[1].get("label", c2), labelpad=4)
        ax.set_zlabel(config["main_objective"].get("label", main), labelpad=4)
        ax.view_init(elev=27, azim=-135)
        ax.set_title("Constraint-defined feasible domain", pad=10)
        handles = [
            Line2D([], [], marker="o", ls="", mfc=PALETTE["green"], mec="white", label="Feasible"),
            Line2D([], [], marker="o", ls="", mfc=PALETTE["red"], mec="white", label="Infeasible"),
        ]
        ax.legend(handles=handles, loc="upper left", frameon=False)
        fig_files += save_fig(fig, out_dir, "01_constraint_feasible_domain_3D")
    elif len(constraints) == 1:
        c1 = constraints[0]["column"]
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        ax.scatter(data[c1], data[main], s=18, c=np.where(data["feasible"], PALETTE["green"], PALETTE["red"]), alpha=np.where(data["feasible"], 0.75, 0.25), edgecolor="white", linewidth=0.15)
        thr = constraints[0]["threshold"]
        ax.axvline(thr, ls="--", lw=1.2, color=PALETTE["black"])
        ax.set_xlabel(constraints[0].get("label", c1))
        ax.set_ylabel(config["main_objective"].get("label", main))
        ax.set_title("Constraint-defined feasible domain")
        boxed_axis(ax)
        fig_files += save_fig(fig, out_dir, "01_constraint_feasible_domain")
    return fig_files


def plot_cpf_capr_map(result: Dict[str, Any], config: Dict[str, Any], out_dir: Path) -> List[str]:
    apply_style(font_scale=1.15)
    feasible = result["feasible"]
    capr_top = result["capr_top"]
    main = config["main_objective"]["column"]
    aux = config["aux_objective"]["column"]
    main_label = config["main_objective"].get("label", main)
    aux_label = config["aux_objective"].get("label", aux)
    order, display, colors = labels_and_colors(config)

    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    ax.scatter(feasible[aux], feasible[main], s=16, color=PALETTE["grey2"], alpha=0.55, edgecolor="none", label="Feasible")
    for lab in order:
        sub = feasible.loc[feasible["capr_label"] == lab]
        if len(sub):
            ax.scatter(sub[aux], sub[main], s=25, color=colors[lab], alpha=0.78, edgecolor="white", linewidth=0.25, label=display.get(lab, lab))
    cpf = feasible.loc[feasible["CPF"]].sort_values(aux)
    ax.plot(cpf[aux], cpf[main], color=PALETTE["black"], lw=1.8, label=f"CPF (n={len(cpf)})", zorder=5)
    ax.scatter(cpf[aux], cpf[main], s=34, color=PALETTE["black"], edgecolor="white", linewidth=0.25, zorder=6)
    ax.scatter(capr_top[aux], capr_top[main], s=95, facecolor="none", edgecolor=PALETTE["orange"], linewidth=1.35, label=f"CAPR top-{result['top_k']}", zorder=7)
    overlap = set(capr_top["uid"].astype(int)) & set(cpf["uid"].astype(int))
    if overlap:
        ov = feasible.loc[feasible["uid"].isin(overlap)]
        ax.scatter(ov[aux], ov[main], s=115, marker="*", color=PALETTE["gold"], edgecolor=PALETTE["black"], linewidth=0.35, label="CPF ∩ CAPR", zorder=8)
    ax.set_xlabel(aux_label)
    ax.set_ylabel(main_label)
    ax.set_title("CPF–CAPR selection map")
    boxed_axis(ax)
    ax.legend(frameon=False, loc="best", ncol=1)
    txt = f"CPF={result['summary']['cpf_size']} | CAPR={result['summary']['capr_topk']} | Overlap={result['summary']['overlap']} | J={result['summary']['jaccard']:.2f}"
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, ha="left", va="top", fontsize=7.8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE["grey2"], alpha=0.95))
    return save_fig(fig, out_dir, "02_CPF_CAPR_selection_map")


def plot_weight_scan(result: Dict[str, Any], config: Dict[str, Any], out_dir: Path) -> List[str]:
    apply_style(font_scale=1.1)
    scan = result["scan"]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.axvspan(0, config.get("w_low", 0.33), color=CLASS_COLORS[0], alpha=0.08, lw=0)
    ax.axvspan(config.get("w_low", 0.33), config.get("w_high", 0.67), color=CLASS_COLORS[1], alpha=0.08, lw=0)
    ax.axvspan(config.get("w_high", 0.67), 1, color=CLASS_COLORS[2], alpha=0.08, lw=0)
    ax.plot(scan["w"], scan["cpf_jaccard"], color=PALETTE["black"], lw=1.9, label="CPF Jaccard")
    ax.plot(scan["w"], scan["cpf_overlap_ratio"], color=PALETTE["blue_dark"], lw=1.7, label="CPF overlap ratio")
    for x in [config.get("w_low", 0.33), config.get("w_high", 0.67)]:
        ax.axvline(x, ls="--", lw=1.0, color=PALETTE["grey4"])
    ax.set_xlabel("Preference weight on main objective, w")
    ax.set_ylabel("Top-k agreement with CPF")
    ax.set_ylim(-0.02, 1.04)
    ax.set_title("Weight-scan CPF agreement")
    boxed_axis(ax, x_ticks=5, y_ticks=4)
    ax.legend(frameon=False, loc="best")
    return save_fig(fig, out_dir, "03_CAPR_weight_scan_agreement")


def plot_representative_weight(result: Dict[str, Any], config: Dict[str, Any], out_dir: Path) -> List[str]:
    apply_style(font_scale=1.1)
    feasible = result["feasible"]
    order, display, colors = labels_and_colors(config)
    y_map = {lab: i for i, lab in enumerate(order[::-1])}
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.axvspan(0, config.get("w_low", 0.33), color=CLASS_COLORS[0], alpha=0.10, lw=0)
    ax.axvspan(config.get("w_low", 0.33), config.get("w_high", 0.67), color=CLASS_COLORS[1], alpha=0.10, lw=0)
    ax.axvspan(config.get("w_high", 0.67), 1, color=CLASS_COLORS[2], alpha=0.10, lw=0)
    rng = np.random.default_rng(7)
    for lab in order:
        sub = feasible.loc[feasible["capr_label"] == lab]
        y0 = y_map[lab]
        if len(sub):
            jitter = rng.normal(0, 0.055, len(sub))
            ax.scatter(sub["representative_weight"], y0 + jitter, s=22 + 45 * sub["u_capr_score"], color=colors[lab], alpha=0.62, edgecolor="white", linewidth=0.18)
            med = result["class_rep_weights"].get(lab, float(sub["representative_weight"].median()))
            ax.scatter([med], [y0], marker="D", s=78, color=colors[lab], edgecolor="black", linewidth=0.45, zorder=5)
            ax.text(med, y0 + 0.22, f"w*={med:.2f}\nn={len(sub)}", ha="center", va="bottom", fontsize=7.0, color=PALETTE["black"])
    ax.set_yticks([y_map[lab] for lab in order])
    ax.set_yticklabels([display.get(lab, lab) for lab in order])
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Representative preference weight on main objective, w*")
    ax.set_ylabel("")
    ax.set_title("Stable preference residence and representative weights")
    boxed_axis(ax, x_ticks=5, y_ticks=None, grid=False)
    return save_fig(fig, out_dir, "04_representative_weight_atlas")


def plot_pareto_layers(result: Dict[str, Any], config: Dict[str, Any], out_dir: Path) -> List[str]:
    apply_style(font_scale=1.1)
    feasible = result["feasible"]
    main = config["main_objective"]["column"]
    aux = config["aux_objective"]["column"]
    main_label = config["main_objective"].get("label", main)
    aux_label = config["aux_objective"].get("label", aux)
    order, display, colors = labels_and_colors(config)
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    max_layer = int(min(5, feasible["pareto_layer"].max()))
    for layer in range(max_layer, 0, -1):
        sub = feasible.loc[feasible["pareto_layer"] == layer].sort_values(aux)
        color = PALETTE["black"] if layer == 1 else PALETTE["grey4"]
        alpha = 0.95 if layer == 1 else max(0.25, 0.75 - 0.09 * layer)
        lw = 1.7 if layer == 1 else 0.9
        if len(sub) >= 2:
            ax.plot(sub[aux], sub[main], color=color, alpha=alpha, lw=lw, label=("Layer 1 / CPF" if layer == 1 else f"Layer {layer}"))
        ax.scatter(sub[aux], sub[main], s=14 if layer > 1 else 24, color=color, alpha=alpha, edgecolor="white", linewidth=0.15)
    # preference points on top
    for lab in order:
        sub = feasible.loc[(feasible["capr_label"] == lab) & (feasible["pareto_layer"] <= max_layer)]
        ax.scatter(sub[aux], sub[main], s=24, color=colors[lab], alpha=0.72, edgecolor="white", linewidth=0.2, label=display.get(lab, lab))
    ax.set_xlabel(aux_label)
    ax.set_ylabel(main_label)
    ax.set_title("Constrained Pareto layers under CAPR preferences")
    boxed_axis(ax)
    ax.legend(frameon=False, loc="best", fontsize=6.7)
    return save_fig(fig, out_dir, "05_pareto_layers_preference_overlay")


def plot_layer_matrix(result: Dict[str, Any], config: Dict[str, Any], out_dir: Path) -> List[str]:
    apply_style(font_scale=1.1)
    feasible = result["feasible"]
    order, display, colors = labels_and_colors(config)
    max_layer = int(min(6, feasible["pareto_layer"].max()))
    layers = list(range(1, max_layer + 1))
    records = []
    for layer in layers:
        layer_sub = feasible.loc[feasible["pareto_layer"] == layer]
        for lab in order:
            sub = layer_sub.loc[layer_sub["capr_label"] == lab]
            records.append({"layer": layer, "label": lab, "n": len(sub), "utility": float(sub["u_capr_score"].median()) if len(sub) else np.nan})
    mat = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    norm = Normalize(vmin=0, vmax=1)
    max_n = max(1, int(mat["n"].max()))
    for i, lab in enumerate(order):
        for j, layer in enumerate(layers):
            ax.add_patch(Rectangle((i - 0.5, j - 0.5), 1, 1, fc=PALETTE["grey0"], ec="white", lw=1.0))
    for _, r in mat.iterrows():
        i = order.index(r["label"])
        j = layers.index(int(r["layer"]))
        n = int(r["n"])
        if n:
            size = 120 + 1050 * np.sqrt(n / max_n)
            ax.scatter(i, j, s=size, color=CMAP_MATRIX(norm(r["utility"])), edgecolor=PALETTE["black"] if int(r["layer"]) == 1 else PALETTE["grey3"], linewidth=0.65)
            ax.text(i, j, str(n), ha="center", va="center", fontsize=8.0, weight="bold")
        else:
            ax.text(i, j, "0", ha="center", va="center", fontsize=7.2, color=PALETTE["grey3"])
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([display.get(l, l).replace(" preferred", "\npreferred") for l in order])
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels([f"L{l}" for l in layers])
    ax.invert_yaxis()
    ax.set_xlabel("CAPR preference class")
    ax.set_ylabel("Pareto layer")
    ax.set_title("Pareto layer × CAPR preference matrix")
    boxed_axis(ax, x_ticks=None, y_ticks=None, grid=False)
    ax.tick_params(length=0)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=CMAP_MATRIX)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.045, pad=0.035)
    cbar.set_label("Median CAPR utility")
    cbar.ax.tick_params(labelsize=7, direction="in")
    return save_fig(fig, out_dir, "06_layer_preference_matrix")


def plot_fingerprint(result: Dict[str, Any], config: Dict[str, Any], out_dir: Path) -> List[str]:
    apply_style(font_scale=1.1)
    feasible = result["feasible"]
    order, display, colors = labels_and_colors(config)
    metric_cols = [("u_main", config["main_objective"].get("label", "Main")), ("u_aux", config["aux_objective"].get("label", "Aux"))]
    for con in config.get("constraints", []):
        col = f"u_{con['column']}"
        if col in feasible.columns:
            metric_cols.append((col, con.get("label", con["column"])))
    metric_cols.append(("u_capr_score", "CAPR"))
    heat = []
    row_labels = []
    for lab in order:
        sub = feasible.loc[feasible["capr_label"] == lab]
        row_labels.append(f"{display.get(lab, lab)}\n(n={len(sub)})")
        heat.append([float(sub[c].median()) if len(sub) else np.nan for c, _ in metric_cols])
    heat = np.asarray(heat, dtype=float)
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    im = ax.imshow(np.nan_to_num(heat, nan=0.0), cmap=CMAP_MATRIX, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(metric_cols)))
    ax.set_xticklabels([lab for _, lab in metric_cols], rotation=0, fontsize=7.1)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=7.5)
    ax.set_xticks(np.arange(-0.5, len(metric_cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            val = heat[i, j]
            ax.text(j, i, "–" if not np.isfinite(val) else f"{val:.2f}", ha="center", va="center", fontsize=8.1, color="black", weight="bold" if np.isfinite(val) and val >= 0.8 else "normal")
    ax.set_xlabel("Median normalized utility")
    ax.set_ylabel("")
    ax.set_title("Preference fingerprint")
    boxed_axis(ax, x_ticks=None, y_ticks=None, grid=False)
    ax.tick_params(length=0)
    return save_fig(fig, out_dir, "07_preference_fingerprint")



def plot_upf_cpf_benchmark(result: Dict[str, Any], config: Dict[str, Any], out_dir: Path) -> List[str]:
    """High-level comparison of the first three Pareto methods: UPF, CPF and Pareto layering."""
    apply_style(font_scale=1.0)
    data = result["data"]
    feasible = result["feasible"]
    main = config["main_objective"]["column"]
    aux = config["aux_objective"]["column"]
    main_label = config["main_objective"].get("label", main)
    aux_label = config["aux_objective"].get("label", aux)

    upf = data.loc[data["UPF"]].sort_values(aux)
    cpf = feasible.loc[feasible["CPF"]].sort_values(aux)
    top = result["capr_top"].sort_values(aux)

    fig, axes = plt.subplots(1, 3, figsize=(12.3, 3.95), gridspec_kw={"wspace": 0.34})

    # Panel A: all data, feasible, UPF, CPF, CAPR top-k in one polished landscape.
    ax = axes[0]
    ax.scatter(data[aux], data[main], s=8, color=PALETTE["grey2"], alpha=0.32, edgecolor="none", label="All samples")
    ax.scatter(data.loc[data["feasible"], aux], data.loc[data["feasible"], main], s=10, color="#9CC6B4", alpha=0.42, edgecolor="none", label="Feasible domain")
    if len(upf):
        ax.plot(upf[aux], upf[main], color=PALETTE["blue"], lw=1.65, alpha=0.95)
        ax.scatter(upf[aux], upf[main], s=24, color=PALETTE["blue"], edgecolor="white", linewidth=0.35, zorder=4, label="UPF")
    if len(cpf):
        ax.plot(cpf[aux], cpf[main], color=PALETTE["black"], lw=1.55, alpha=0.95)
        ax.scatter(cpf[aux], cpf[main], s=24, color=PALETTE["black"], edgecolor="white", linewidth=0.35, zorder=5, label="CPF")
    if len(top):
        ax.scatter(top[aux], top[main], s=68, facecolor="none", edgecolor=PALETTE["orange"], linewidth=1.15, zorder=6, label="CAPR top-k")
    ax.set_xlabel(aux_label)
    ax.set_ylabel(main_label)
    ax.set_title("UPF–CPF–CAPR objective landscape")
    boxed_axis(ax)
    ax.legend(frameon=False, loc="best", fontsize=6.7)

    # Panel B: benchmark summary bars.
    ax = axes[1]
    bar_labels = ["UPF", "UPF ∩ feasible", "CPF", "CAPR top-k"]
    bar_values = [
        result["summary"]["upf_size"],
        result["summary"]["upf_feasible"],
        result["summary"]["cpf_size"],
        result["summary"]["capr_topk"],
    ]
    bar_colors = [PALETTE["blue"], "#73B39A", PALETTE["black"], PALETTE["orange"]]
    y = np.arange(len(bar_labels))
    ax.barh(y, bar_values, color=bar_colors, alpha=0.92, height=0.66)
    for yi, v in enumerate(bar_values):
        ax.text(v + max(bar_values) * 0.02 + 0.2, yi, str(int(v)), va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(bar_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Number of selected candidates")
    ax.set_title("Pareto benchmark sizes")
    boxed_axis(ax, x_ticks=5, y_ticks=None)

    # Panel C: pairwise overlap heatmap.
    ax = axes[2]
    methods = ["UPF", "CPF", "CAPR_topk"]
    overlap = np.eye(3)
    label_map = {"UPF": "UPF", "CPF": "CPF", "CAPR_topk": "CAPR top-k"}
    sets = {
        "UPF": set(data.loc[data["UPF"], "uid"].astype(int)),
        "CPF": set(feasible.loc[feasible["CPF"], "uid"].astype(int)),
        "CAPR_topk": set(result["capr_top"]["uid"].astype(int)),
    }
    for i, a in enumerate(methods):
        for j, b in enumerate(methods):
            union = sets[a] | sets[b]
            overlap[i, j] = len(sets[a] & sets[b]) / max(1, len(union))
    im = ax.imshow(overlap, cmap=CMAP_MATRIX, vmin=0, vmax=1)
    ax.set_xticks(np.arange(3))
    ax.set_yticks(np.arange(3))
    ax.set_xticklabels([label_map[m] for m in methods], rotation=20, ha="right")
    ax.set_yticklabels([label_map[m] for m in methods])
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{overlap[i,j]:.2f}", ha="center", va="center", fontsize=8.8, fontweight="bold", color="black")
    ax.set_title("Pairwise Jaccard overlap")
    boxed_axis(ax, x_ticks=None, y_ticks=None, grid=False)
    ax.tick_params(length=0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cbar.set_label("Jaccard")
    cbar.ax.tick_params(labelsize=7)

    return save_fig(fig, out_dir, "00_pareto_benchmark_dashboard")


def plot_upf_vs_cpf_projection(result: Dict[str, Any], config: Dict[str, Any], out_dir: Path) -> List[str]:
    apply_style(font_scale=1.0)
    data = result["data"]
    feasible = result["feasible"]
    main = config["main_objective"]["column"]
    aux = config["aux_objective"]["column"]
    main_label = config["main_objective"].get("label", main)
    aux_label = config["aux_objective"].get("label", aux)

    upf = data.loc[data["UPF"]].sort_values(aux)
    cpf = feasible.loc[feasible["CPF"]].sort_values(aux)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={"wspace": 0.30})
    ax = axes[0]
    ax.scatter(data[aux], data[main], s=9, color=PALETTE["grey2"], alpha=0.34, edgecolor="none")
    ax.scatter(data.loc[~data["feasible"], aux], data.loc[~data["feasible"], main], s=9, color="#D9DDE3", alpha=0.45, edgecolor="none")
    if len(upf):
        ax.plot(upf[aux], upf[main], color=PALETTE["blue"], lw=1.7)
        ax.scatter(upf[aux], upf[main], s=24, color=PALETTE["blue"], edgecolor="white", linewidth=0.35)
    ax.set_xlabel(aux_label)
    ax.set_ylabel(main_label)
    ax.set_title("Unconstrained Pareto front (UPF)")
    boxed_axis(ax)

    ax = axes[1]
    ax.scatter(feasible[aux], feasible[main], s=10, color="#B8D7CA", alpha=0.42, edgecolor="none")
    if len(cpf):
        ax.plot(cpf[aux], cpf[main], color=PALETTE["black"], lw=1.7)
        ax.scatter(cpf[aux], cpf[main], s=24, color=PALETTE["black"], edgecolor="white", linewidth=0.35)
    ax.set_xlabel(aux_label)
    ax.set_ylabel(main_label)
    ax.set_title("Constrained Pareto front (CPF)")
    boxed_axis(ax)

    return save_fig(fig, out_dir, "01_upf_vs_cpf_projection")

def plot_case3_raw_comparison(result: Dict[str, Any], config: Dict[str, Any], out_dir: Path) -> List[str]:
    if config.get("id") != "case3" or "BDE" not in result["data"].columns or "Q" not in result["data"].columns:
        return []
    apply_style(font_scale=1.0)
    data = result["data"].copy()
    feasible = result["feasible"]
    bde_thr = config["constraints"][0]["threshold"]
    cpf_bdeq_mask = pareto_mask_raw_scan(feasible, main_col="Q", main_dir="max", aux_col="BDE", aux_dir="max")
    cpf_bdeq = feasible.loc[cpf_bdeq_mask].sort_values("BDE")
    # Case-3 row-1 logic: k is the BDE-Q CPF size, not the SAS-Q CPF size.
    k = max(1, int(len(cpf_bdeq)))
    raw_q = data.sort_values(["Q", "BDE"], ascending=[False, False]).head(k)
    capr_q = feasible.sort_values(["Q", "BDE", "SAScore"], ascending=[False, False, True]).head(k)
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8), gridspec_kw={"wspace": 0.36})
    ax = axes[0]
    ax.axvspan(bde_thr, data["BDE"].max(), color=PALETTE["blue"], alpha=0.08, lw=0)
    ax.scatter(data["BDE"], data["Q"], s=8, color=PALETTE["grey2"], alpha=0.42, edgecolor="none")
    ax.plot(cpf_bdeq["BDE"], cpf_bdeq["Q"], color=PALETTE["black"], lw=1.5, label="BDE-Q CPF")
    ax.scatter(cpf_bdeq["BDE"], cpf_bdeq["Q"], s=24, color=PALETTE["black"], edgecolor="white", linewidth=0.2)
    ax.scatter(capr_q["BDE"], capr_q["Q"], s=75, facecolor="none", edgecolor=PALETTE["orange"], linewidth=1.0, label="Q-ranked top-k")
    ax.axvline(bde_thr, ls="--", lw=1.0, color=PALETTE["black"])
    ax.set_xlabel("BDE (kJ mol⁻¹)"); ax.set_ylabel("Q"); ax.set_title("BDE-Q feasible ranking")
    boxed_axis(ax)
    ax.legend(frameon=False, loc="best")
    ax = axes[1]
    methods = [("Raw Q", raw_q), ("CPF", cpf_bdeq), ("Q-rank", capr_q)]
    rng = np.random.default_rng(3)
    for i, (name, sub) in enumerate(methods):
        x = i + rng.uniform(-0.07, 0.07, len(sub))
        pass_mask = sub["BDE"] >= bde_thr
        ax.scatter(x[pass_mask], sub.loc[pass_mask, "Q"], s=22, color=CLASS_COLORS[min(i,2)], edgecolor="white", linewidth=0.2)
        if (~pass_mask).any():
            ax.scatter(x[~pass_mask], sub.loc[~pass_mask, "Q"], s=28, marker="x", color=PALETTE["red"])
        ax.plot([i - 0.18, i + 0.18], [sub["Q"].median(), sub["Q"].median()], color=PALETTE["black"], lw=1.0)
    ax.set_xticks(range(3)); ax.set_xticklabels([m[0] for m in methods]); ax.set_ylabel("Q"); ax.set_title("Top-k Q distribution"); boxed_axis(ax, x_ticks=None)
    ax = axes[2]
    for i, (name, sub) in enumerate(methods):
        pass_rate = (sub["BDE"] >= bde_thr).mean() * 100
        ax.barh(i, pass_rate, color=CLASS_COLORS[min(i,2)], alpha=0.85)
        ax.text(pass_rate + 1, i, f"{pass_rate:.0f}%", va="center", fontsize=8)
    ax.set_yticks(range(3)); ax.set_yticklabels([m[0] for m in methods]); ax.set_xlim(0, 105); ax.set_xlabel("BDE-pass fraction (%)"); ax.set_title("Constraint compliance"); boxed_axis(ax, x_ticks=4, y_ticks=None)
    return save_fig(fig, out_dir, "00_case3_raw_CPF_CAPR_comparison")


def plot_combined_summary(result: Dict[str, Any], config: Dict[str, Any], out_dir: Path) -> List[str]:
    apply_style(font_scale=0.95)
    feasible = result["feasible"]
    capr_top = result["capr_top"]
    scan = result["scan"]
    sens = result["sensitivity"]
    main = config["main_objective"]["column"]
    aux = config["aux_objective"]["column"]
    main_label = config["main_objective"].get("label", main)
    aux_label = config["aux_objective"].get("label", aux)
    order, display, colors = labels_and_colors(config)

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.6), gridspec_kw={"wspace": 0.42, "hspace": 0.46})
    ax = axes[0,0]
    ax.scatter(feasible[aux], feasible[main], s=8, color=PALETTE["grey2"], alpha=0.6)
    cpf = feasible.loc[feasible["CPF"]].sort_values(aux)
    ax.plot(cpf[aux], cpf[main], color=PALETTE["black"], lw=1.35)
    ax.scatter(capr_top[aux], capr_top[main], s=40, facecolor="none", edgecolor=PALETTE["orange"], lw=0.8)
    ax.set_xlabel(aux_label); ax.set_ylabel(main_label); ax.set_title("CPF-CAPR map"); boxed_axis(ax)

    ax = axes[0,1]
    ax.plot(scan["w"], scan["cpf_jaccard"], color=PALETTE["black"], lw=1.3, label="Jaccard")
    ax.plot(scan["w"], scan["cpf_overlap_ratio"], color=PALETTE["blue"], lw=1.1, label="Overlap")
    ax.axvline(config.get("w_low",0.33), ls="--", lw=0.8, color=PALETTE["grey4"]); ax.axvline(config.get("w_high",0.67), ls="--", lw=0.8, color=PALETTE["grey4"])
    ax.set_xlabel("w"); ax.set_ylabel("Agreement"); ax.set_ylim(-0.02,1.04); ax.set_title("Weight scan"); boxed_axis(ax); ax.legend(frameon=False)

    ax = axes[0,2]
    for lab in order:
        sub = feasible.loc[feasible["capr_label"] == lab]
        ax.hist(sub["representative_weight"], bins=np.linspace(0,1,26), histtype="stepfilled", alpha=0.45, color=colors[lab], label=display.get(lab, lab))
    ax.set_xlabel("Representative w*"); ax.set_ylabel("Count"); ax.set_title("Preference residence"); boxed_axis(ax); ax.legend(frameon=False, fontsize=5.8)

    ax = axes[1,0]
    max_layer = min(5, int(feasible["pareto_layer"].max()))
    for layer in range(max_layer,0,-1):
        sub = feasible.loc[feasible["pareto_layer"] == layer].sort_values(aux)
        ax.plot(sub[aux], sub[main], lw=1.2 if layer==1 else 0.7, color=PALETTE["black"] if layer==1 else PALETTE["grey3"], alpha=0.9 if layer==1 else 0.55)
    ax.set_xlabel(aux_label); ax.set_ylabel(main_label); ax.set_title("Pareto layers"); boxed_axis(ax)

    ax = axes[1,1]
    if len(sens):
        ax.plot(sens["W_LOW"], sens["topk_overlap_ratio"], color=PALETTE["black"], lw=1.25, label="Top-k overlap")
        ax.plot(sens["W_LOW"], sens["rank_spearman"], color=PALETTE["blue_dark"], lw=1.15, label="Rank stability")
        ax.plot(sens["W_LOW"], sens["class_consistency"], color=PALETTE["green_dark"], lw=1.15, label="Class consistency")
        ax.axvline(config.get("w_low",0.33), ls="--", lw=0.8, color=PALETTE["grey4"])
    ax.set_xlabel("W_LOW"); ax.set_ylabel("Stability"); ax.set_title("Boundary sensitivity"); boxed_axis(ax); ax.legend(frameon=False, fontsize=5.8)

    ax = axes[1,2]
    metrics = ["u_main", "u_aux", "u_capr_score"]
    heat = []
    for lab in order:
        sub = feasible.loc[feasible["capr_label"]==lab]
        heat.append([float(sub[m].median()) if len(sub) else 0 for m in metrics])
    heat = np.array(heat)
    ax.imshow(heat, cmap=CMAP_MATRIX, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels(["Main", "Aux", "CAPR"])
    ax.set_yticks(range(len(order))); ax.set_yticklabels([display.get(l,l) for l in order], fontsize=6.0)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            ax.text(j,i,f"{heat[i,j]:.2f}",ha="center",va="center",fontsize=7)
    ax.set_title("Fingerprint"); boxed_axis(ax, x_ticks=None, y_ticks=None, grid=False); ax.tick_params(length=0)
    return save_fig(fig, out_dir, "08_combined_CAPR_summary_2x3")


def generate_all_figures(result: Dict[str, Any], config: Dict[str, Any], out_dir: Path) -> List[str]:
    ensure_dir(out_dir)
    files: List[str] = []
    files += plot_upf_cpf_benchmark(result, config, out_dir)
    files += plot_upf_vs_cpf_projection(result, config, out_dir)
    files += plot_case3_raw_comparison(result, config, out_dir)
    files += plot_constraint_overview(result, config, out_dir)
    files += plot_cpf_capr_map(result, config, out_dir)
    files += plot_weight_scan(result, config, out_dir)
    files += plot_representative_weight(result, config, out_dir)
    files += plot_pareto_layers(result, config, out_dir)
    files += plot_layer_matrix(result, config, out_dir)
    files += plot_fingerprint(result, config, out_dir)
    files += plot_combined_summary(result, config, out_dir)
    return files
