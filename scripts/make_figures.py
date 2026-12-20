"""Make all result figures (one command).

  python -m scripts.make_figures

figures/heatmap_delta_nll_vs_b4.png   type x severity NLL gain of QR-ATS over B4
figures/severity_curves.png           macro held-out NLL vs severity
figures/family_bars.png               per-family NLL (mean ± SD over seeds)
figures/reliability.png               pooled held-out reliability: B0, B4, QR-ATS
figures/temperature_by_severity.png   mean temperature vs severity
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis import FAMILIES, family_by_seed, held_out, severity_by_seed
from src.baselines import METHOD_LABELS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHOW = ["B0", "B2", "B3", "B4", "A1", "A2", "QRATS"]
COLORS = {"B0": "#9e9e9e", "B1": "#bdbdbd", "B2": "#6d8fb3", "B3": "#8c6bb1", "B4": "#e08a2c",
          "B5": "#c2a83e", "A1": "#5aa469", "A2": "#b5651d", "A3": "#7f7f7f", "QRATS": "#1f4e9c"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.results / "per_condition_metrics.csv")
    methods = [m for m in SHOW if m in set(df.method)]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Heatmap: Delta NLL = NLL(B4) - NLL(QR-ATS); positive = QR-ATS better.
    h = held_out(df)
    piv = h.pivot_table(index=["model_seed", "corruption_type", "severity"], columns="method", values="nll")
    delta = (piv["B4"] - piv["QRATS"]).groupby(["corruption_type", "severity"]).mean().unstack()
    order = [t for f in FAMILIES for t in sorted(h[h.family == f].corruption_type.unique())]
    delta = delta.reindex(order)
    lim = float(np.nanmax(np.abs(delta.values))) or 1e-6
    fig, ax = plt.subplots(figsize=(5.2, 6))
    im = ax.imshow(delta.values, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(5), [f"s{s}" for s in delta.columns])
    ax.set_yticks(range(len(order)), order)
    for i in range(delta.shape[0]):
        for j in range(delta.shape[1]):
            ax.text(j, i, f"{delta.values[i, j]:+.3f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="NLL(B4) − NLL(QR-ATS)  (>0: QR-ATS better)")
    ax.set_title("Held-out NLL gain vs matched logits-only (mean of 3 seeds)")
    fig.tight_layout()
    fig.savefig(args.out / "heatmap_delta_nll_vs_b4.png", dpi=200)
    plt.close(fig)

    # Severity curves
    sev = severity_by_seed(df, "nll")
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for m in methods:
        s = sev[sev.method == m].groupby("severity")["nll"]
        mean, sd = s.mean(), s.std(ddof=1)
        ax.errorbar(mean.index, mean.values, yerr=sd.values, label=METHOD_LABELS[m], color=COLORS[m],
                    lw=2.2 if m == "QRATS" else 1.3, capsize=2, marker="o", ms=3)
    ax.set_xlabel("Severity")
    ax.set_ylabel("Macro held-out NLL")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(args.out / "severity_curves.png", dpi=200)
    plt.close(fig)

    # Family bars
    fam = family_by_seed(df, "nll")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    width = 0.8 / len(methods)
    for k, m in enumerate(methods):
        g = fam[fam.method == m].groupby("family")["nll"]
        mean, sd = g.mean().reindex(FAMILIES), g.std(ddof=1).reindex(FAMILIES)
        ax.bar(np.arange(4) + k * width, mean.values, width, yerr=sd.values, label=METHOD_LABELS[m],
               color=COLORS[m], capsize=2)
    ax.set_xticks(np.arange(4) + width * (len(methods) - 1) / 2, FAMILIES)
    ax.set_ylabel("Held-out NLL")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(args.out / "family_bars.png", dpi=200)
    plt.close(fig)

    # Reliability diagram pooled over seeds and folds
    rel = pd.read_csv(args.results / "reliability_bins.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, m in zip(axes, ["B0", "B4", "QRATS"]):
        r = rel[rel.method == m].copy()
        r["sc"], r["sa"] = r["count"] * r["mean_confidence"].fillna(0), r["count"] * r["accuracy"].fillna(0)
        g = r.groupby("bin")[["count", "sc", "sa"]].sum()
        ok = g["count"] > 0
        conf, acc = g.sc[ok] / g["count"][ok], g.sa[ok] / g["count"][ok]
        ece = float((g["count"][ok] / g["count"].sum() * (acc - conf).abs()).sum())
        centers = (g.index[ok] + 0.5) / 15
        ax.bar(centers, acc, width=1 / 15, color=COLORS[m], alpha=0.8, edgecolor="white")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_title(f"{METHOD_LABELS[m]}\npooled ECE = {ece:.3f}", fontsize=9)
        ax.set_xlabel("Confidence")
    axes[0].set_ylabel("Accuracy")
    fig.tight_layout()
    fig.savefig(args.out / "reliability.png", dpi=200)
    plt.close(fig)

    # Mean temperature vs severity
    t = h.groupby(["method", "severity"])["mean_temperature"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for m in [x for x in ["B2", "B3", "B4", "A1", "QRATS"] if x in t.columns]:
        ax.plot(t.index, t[m], marker="o", ms=3, label=METHOD_LABELS[m], color=COLORS[m])
    ax.set_xlabel("Severity")
    ax.set_ylabel("Mean temperature T")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(args.out / "temperature_by_severity.png", dpi=200)
    plt.close(fig)
    print(f"Figures written to {args.out}")


if __name__ == "__main__":
    main()
