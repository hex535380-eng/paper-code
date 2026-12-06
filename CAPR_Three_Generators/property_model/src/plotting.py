"""
Publication-quality figures (white background, minimal, black type).
All figures read the saved result tables, so plotting is decoupled from fitting.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (PLOT_RC, COLOR_MAIN, COLOR_WARN, COLOR_BAD, COLOR_GREY,
                    FIG_DIR, TEST_DIR, OOD_DIR, FB_DIR, TAB_DIR, TARGETS)
plt.rcParams.update(PLOT_RC)


def plot_parity(target):
    d = pd.read_csv(TEST_DIR / f"test_predictions_{target}.csv")
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.scatter(d["y"], d["pred"], s=14, fc=COLOR_MAIN, ec="none", alpha=0.75)
    lo = min(d["y"].min(), d["pred"].min())
    hi = max(d["y"].max(), d["pred"].max())
    ax.plot([lo, hi], [lo, hi], color="#333333", lw=1.0)
    ax.set_xlabel(f"Observed {target}")
    ax.set_ylabel(f"Predicted {target}")
    met = pd.read_csv(TAB_DIR / f"external_test_{target}.csv").iloc[0]
    ax.set_title(f"R$^2$={met['R2']:.3f}, MAE={met['MAE']:.2f}, RMSE={met['RMSE']:.2f}",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"parity_{target}.png")
    plt.close(fig)


def plot_conformal(target):
    d = pd.read_csv(TAB_DIR / f"conformal_coverage_{target}.csv")
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    methods = ["native", "cross_cqr", "symmetric"]
    labels = ["Native posterior", "Cross-conformal (CQR)", "Symmetric conformal"]
    x = np.arange(len(d["level"].unique()))
    w = 0.25
    for i, (m, lab) in enumerate(zip(methods, labels)):
        sub = d[d["method"] == m].sort_values("level")
        ax.bar(x + (i - 1) * w, sub["PICP"], width=w, label=lab,
               color=[COLOR_GREY, COLOR_MAIN, COLOR_WARN][i])
    for j, lv in enumerate(sorted(d["level"].unique())):
        ax.axhline(lv, xmin=0, xmax=1, color="#888888", lw=0.7, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(lv*100)}%" for lv in sorted(d["level"].unique())])
    ax.set_ylabel("Empirical coverage (PICP)")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"conformal_{target}.png")
    plt.close(fig)


def plot_williams(target):
    d = pd.read_csv(OOD_DIR / f"ood_scores_{target}.csv")
    with open(OOD_DIR / f"ood_{target}.json") as f:
        meta = json.load(f)
    # standardised residual proxy
    sr = d["abs_error"] / d["abs_error"].std()
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.scatter(d["leverage"], sr, s=14, fc=COLOR_MAIN, ec="none", alpha=0.7)
    ax.axvline(meta["hat_threshold"], color=COLOR_BAD, lw=1.0, ls="--")
    ax.axhline(3, color="#888888", lw=0.8, ls=":")
    ax.axhline(-3, color="#888888", lw=0.8, ls=":")
    ax.set_xlabel("Leverage $h_i$")
    ax.set_ylabel("Standardised |residual|")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"williams_{target}.png")
    plt.close(fig)


def plot_novelty(target):
    with open(OOD_DIR / f"ood_{target}.json") as f:
        meta = json.load(f)
    s = pd.DataFrame(meta["stratified"])
    fig, ax1 = plt.subplots(figsize=(4.6, 3.4))
    ax1.plot(range(len(s)), s["abs_error_mean"], "-o", ms=4, color=COLOR_BAD,
             label="Mean abs. error")
    ax1.plot(range(len(s)), s["width_mean"], "-s", ms=4, color=COLOR_MAIN,
             label="Mean 90% width")
    ax1.set_xlabel("Novelty bin (low $\\rightarrow$ high)")
    ax1.set_ylabel("Error / interval width")
    ax2 = ax1.twinx()
    ax2.plot(range(len(s)), s["coverage"], "^", ms=4, color=COLOR_WARN,
             label="Coverage")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Coverage")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"novelty_{target}.png")
    plt.close(fig)


def plot_feedback(target):
    d = pd.read_csv(FB_DIR / f"feedback_{target}.csv")
    agg = d.groupby(["round", "strategy"], as_index=False)["cum_hits"].mean()
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    style = {"random": (COLOR_GREY, ":"), "greedy_point": (COLOR_WARN, "--"),
             "UCB": (COLOR_MAIN, "-"), "EI": (COLOR_BAD, "-"), "PI": ("#5b8c3e", "-")}
    for s, (c, ls) in style.items():
        sub = agg[agg["strategy"] == s]
        ax.plot(sub["round"], sub["cum_hits"], ls, color=c, lw=1.2, label=s)
    ax.set_xlabel("Feedback round")
    ax.set_ylabel("Cumulative molecules meeting threshold")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"feedback_{target}.png")
    plt.close(fig)


def main():
    for t in TARGETS:
        plot_parity(t)
        plot_conformal(t)
        plot_williams(t)
        plot_novelty(t)
        plot_feedback(t)
    print("figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
