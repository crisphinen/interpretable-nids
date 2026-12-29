#!/usr/bin/env python3
# Fidelity figures from the NeSy-NIDS models:
#   threshold_drift5_{ctu,cic}   per-condition drift (learned - initial), bars = five-seed mean,
#                                dots = seeds (fig:threshdrift); reads results/nesy/fidelity_{ds}.json
#   rule_selectivity1_{ctu,cic}  mean hard activation per rule and known class, seed 0
#                                (fig:ruleactiv); reads results/nesy/{ds}_nesy_s0_selectivity.json
# The CTU figures use ctuk and the CIC figures cicr. Output: results/figures/ (PDF + PNG).
#
# usage: python -m nesy.make_fidelity_figures
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "nesy"
OUT = ROOT / "results" / "figures"
PANELS = [("ctuk", "ctu", "CTU-IoT-23"), ("cicr", "cic", "CIC-IoT-2023")]
# drawn at the printed size (one IEEE column is 3.5 in), so the sizes below are the sizes on the page
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 8, "axes.labelsize": 8,
                     "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2,
                     "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.015,
                     "figure.constrained_layout.w_pad": 0.015})


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"  {OUT / stem}.pdf")


def drift_figure(ds, short, title):
    d = json.loads((RES / f"fidelity_{ds}.json").read_text())["threshold_drift"]
    V = np.array(d["drift_per_seed"]); mean = V.mean(0); ys = np.arange(len(mean))
    fig, ax = plt.subplots(figsize=(3.5, 0.106 * len(mean) + 0.42))
    ax.barh(ys, mean, color=np.where(mean > 0, "#d62728", "#1f77b4"), alpha=0.8, height=0.65)
    for v in V:
        ax.scatter(v, ys, s=5, color="#222", linewidths=0, zorder=5)
    ax.axvline(0, color="#333", lw=0.7, ls="--")
    ax.set_yticks(ys); ax.set_yticklabels(d["labels"], fontsize=7)
    ax.set_ylim(len(mean) - 0.4, -0.6)
    ax.set_xlabel("Learned \N{MINUS SIGN} initial threshold", labelpad=1)
    ax.set_title(f"{title} (5 seeds, mean pairwise $r$ = {d['mean_pairwise_r']:.2f})", pad=3)
    save(fig, f"threshold_drift5_{short}")


def selectivity_figure(ds, short, title):
    sel = json.loads((RES / f"{ds}_nesy_s0_selectivity.json").read_text())
    rules = list(sel); classes = list(sel[rules[0]])
    M = np.array([[sel[r][c] for c in classes] for r in rules])
    fig, ax = plt.subplots(figsize=(3.5, 0.145 * len(rules) + 0.52))
    im = ax.imshow(M, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, fontsize=7, rotation=15, ha="right",
                                                          rotation_mode="anchor")
    ax.set_yticks(range(len(rules))); ax.set_yticklabels(rules)
    for i in range(len(rules)):
        for j in range(len(classes)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if M[i, j] > 0.55 else "#333")
    ax.set_title(f"{title} (seed 0, $k$ = 10)", pad=3)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02); cb.set_label("Mean activation", labelpad=2)
    cb.outline.set_linewidth(0.6)
    save(fig, f"rule_selectivity1_{short}")


if __name__ == "__main__":
    for ds, short, title in PANELS:
        drift_figure(ds, short, title)
        selectivity_figure(ds, short, title)
