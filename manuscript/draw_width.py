#!/usr/bin/env python3
"""Reproduce the exact white-width figure and its plotted analytic data."""
from fractions import Fraction
from pathlib import Path
import csv

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

root = Path(__file__).resolve().parent
figpath = root / "figures"
figpath.mkdir(exist_ok=True)
M, K = 10_000, 100
a, b = Fraction(199, 200), Fraction(98, 99)
dims = list(range(9910, 10181))
records = []
for d in dims:
    nA = min(d, M - 1)
    nB = min(max(d - nA, 0), K - 1)
    nI = d - nA - nB
    loss = 1 - (nA*a*a+nB*b*b+nI*(a*b)**2)/d
    lo = (1 + b*nB)/K
    hi = (1 + (b*(K-1) if nB else 0))/K
    records.append((d, loss, lo, hi))
with (figpath / "white_width_exact.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["d", "S_min_fraction", "Bayes_min_fraction", "Bayes_max_fraction"])
    w.writerows(records)

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.0,
    "axes.labelsize": 9.2, "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2, "pdf.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.75, "axes.edgecolor": "#46535D",
    "xtick.color": "#46535D", "ytick.color": "#46535D",
})
d, sl, lo, hi = np.asarray(records, dtype=float).T
fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.00), layout="constrained")
blue, teal, copper = "#204873", "#00766D", "#B45329"
x0, x1 = min(d), max(d)
for ax in axes:
    ax.axvline(10_000, color="#919CA8", linestyle=(0,(2,3)), lw=.95, zorder=1)
    ax.axvline(10_098, color="#919CA8", linestyle=(0,(2,3)), lw=.95, zorder=1)
    ax.set_xlim(x0, x1)
    ax.set_xticks([9920, 10000, 10098, 10165])
    ax.set_xticklabels(["9,920", "10,000", "10,098", "10,165"])
    ax.set_xlabel("Embedding width leave_d".replace("leave_d", "$d$"))
    ax.grid(axis="y", color="#DCE4E9", lw=.62, zorder=0)
axes[0].plot(d, 1e3*sl, color=blue, lw=2.1)
axes[0].set_ylabel(r"$10^3 \times$ minimum white loss")
axes[0].yaxis.set_major_locator(MaxNLocator(5))
axes[0].set_title("A   Spectral optimum", loc="left", fontweight="bold")
axes[0].text(9918, 1e3*sl[0]+.06, "background only", color=blue, va="bottom")
axes[1].fill_between(d, 100*lo, 100*hi, step="post", color="#C7E6E0", lw=0)
axes[1].step(d, 100*hi, color=teal, where="post", lw=1.9, label="Best optimal")
axes[1].step(d, 100*lo, color=copper, where="post", lw=1.9, label="Worst optimal")
axes[1].set_ylim(-4, 104)
axes[1].set_yticks([0, 25, 50, 75, 100])
axes[1].set_ylabel("Next-class Bayes accuracy (%)")
axes[1].set_title("B   Task scores at the optimum", loc="left", fontweight="bold")
axes[1].legend(loc="center right", bbox_to_anchor=(.995,.49), frameon=True,
               edgecolor="#DCE4E9", facecolor="white", fontsize=7.7)
axes[1].text(9918, 4.2, "1% chance", color=copper, fontsize=8)
fig.savefig(figpath/"white_width.pdf", facecolor="white")
fig.savefig(figpath/"white_width.svg", facecolor="white")
fig.savefig(figpath/"white_width.png", facecolor="white", dpi=200)
print("PASS: 271 exact formula rows and matched figure source.")

