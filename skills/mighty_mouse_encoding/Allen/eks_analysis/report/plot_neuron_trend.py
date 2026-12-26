"""Per-neuron view of the headline contrast `eks_smooth thr - C'`: does the gain depend on how well a neuron is predicted already?

One dot per neuron (all 10 sessions pooled, nothing trimmed), x = baseline test BPS (C'), y = `eks_smooth thr` BPS - C' BPS.
Top panel: all neurons + zero line. Bottom strip (same x): mean (+-1 SEM) and median of the difference in 10 equal-count bins of the
baseline BPS, zoomed so the trend is visible.
Writes `neuron_trend.png`, `neuron_trend_bins.csv` (the binned numbers) and `neuron_outliers.csv` (every neuron with |diff| > OUT).
The axes are clipped to the view below; the number of neurons outside it is printed on the figure.
Run: python -I plot_neuron_trend.py   (numpy, scipy, matplotlib)
"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).parent
DATA = Path("/Users/dai/Documents/Phd/Research/brainwide_project/code/data")
BASE_ROOT, TEST_ROOT = DATA / "allen_vbn_brainwide_clean", DATA / "allen_vbn_eks_arms" / "eks_smooth_thr"
TAG = "mm_dense_rrr_trial_interp_conf_eye"
EIDS = ["1048189115", "1062755779", "1071300149", "1087720624", "1093638203",
        "1093864136", "1095138995", "1112302803", "1116941914", "1118512505"]
XLIM, YLIM, OUT, NBIN, TOL = (-0.5, 1.8), (-0.42, 0.42), 0.25, 10, 0.005


def load(root, e):
    z = np.load(root / "checkpoints" / f"{TAG}.{e}" / "best/results/in_all" / e / "results.npz", allow_pickle=True)
    return z["neuron_uuid"].astype(str), z["neuron_region"].astype(str), z["neuron_metric"].astype(float)


S, U, R, B, T = [], [], [], [], []
for e in EIDS:
    u, r, b = load(BASE_ROOT, e)
    u2, _, t = load(TEST_ROOT, e)
    assert (u == u2).all(), e
    S += [e] * len(u); U += list(u); R += list(r); B += list(b); T += list(t)
S, U, R, B, T = map(np.array, (S, U, R, B, T))
D = T - B
n = len(D)
rho = spearmanr(B, D)[0]

# ---- binned numbers: equal-count bins of the baseline BPS
edges = np.quantile(B, np.linspace(0, 1, NBIN + 1))
bins = []
for lo, hi, last in zip(edges[:-1], edges[1:], [False] * (NBIN - 1) + [True]):
    m = (B >= lo) & ((B <= hi) if last else (B < hi))
    d = D[m]
    bins.append(dict(lo=lo, hi=hi, n=int(m.sum()), x=float(np.median(B[m])), mean=float(d.mean()), sem=float(d.std(ddof=1) / np.sqrt(m.sum())),
                     median=float(np.median(d)), better=float((d > TOL).mean()), worse=float((d < -TOL).mean())))
with open(HERE / "neuron_trend_bins.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["bin", "baseline_bps_lo", "baseline_bps_hi", "n", "mean_diff", "sem", "median_diff", "frac_better", "frac_worse"])
    for i, b in enumerate(bins, 1):
        w.writerow([i, f"{b['lo']:.4f}", f"{b['hi']:.4f}", b["n"], f"{b['mean']:.5f}", f"{b['sem']:.5f}", f"{b['median']:.5f}",
                    f"{b['better']:.3f}", f"{b['worse']:.3f}"])

# ---- outliers: every neuron with |diff| > OUT, largest first
o = np.where(np.abs(D) > OUT)[0]
o = o[np.argsort(-np.abs(D[o]))]
with open(HERE / "neuron_outliers.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["session", "neuron_uuid", "region", "baseline_bps", "eks_smooth_thr_bps", "diff"])
    for i in o:
        w.writerow([S[i], U[i], R[i], f"{B[i]:.4f}", f"{T[i]:.4f}", f"{D[i]:+.4f}"])
n_out_pos, n_out_neg = int((D[o] > 0).sum()), int((D[o] < 0).sum())
outside = int((~((B >= XLIM[0]) & (B <= XLIM[1]) & (D >= YLIM[0]) & (D <= YLIM[1]))).sum())

# ---- figure (reference palette, light surface); sized so the text stays legible when the README scales it down
SURFACE, INK, INK2, GRID, BASEC = "#ffffff", "#191919", "#555555", "#e7e7e7", "#c2c2c2"
BLUE, RED, DOT = "#257de0", "#ec4647", "#8f8f8f"
plt.rcParams["font.family"] = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
fig = plt.figure(figsize=(10, 8.8), facecolor=SURFACE)
gs = fig.add_gridspec(2, 1, height_ratios=[2.9, 1.5], hspace=0.10, left=0.115, right=0.97, top=0.865, bottom=0.125)
ax = fig.add_subplot(gs[0]); az = fig.add_subplot(gs[1], sharex=ax)
for a in (ax, az):
    a.set_facecolor(SURFACE)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        a.spines[sp].set_color(BASEC)
    a.tick_params(colors=INK2, labelsize=12, length=4, color=BASEC)
    a.grid(color=GRID, lw=0.9, zorder=0)
    a.set_axisbelow(True)
ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)
plt.setp(ax.get_xticklabels(), visible=False)
ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4]); ax.set_yticklabels(["−0.4", "−0.2", "0", "+0.2", "+0.4"])
ax.axhline(0, color=INK, lw=1.4, zorder=2)

big = np.abs(D) > OUT
ax.scatter(B[~big], D[~big], s=9, color=DOT, alpha=0.30, linewidths=0, zorder=1)
ax.scatter(B[big & (D > 0)], D[big & (D > 0)], s=24, color=BLUE, alpha=0.85, linewidths=0, zorder=3)
ax.scatter(B[big & (D < 0)], D[big & (D < 0)], s=24, color=RED, alpha=0.85, linewidths=0, zorder=3)
ax.set_ylabel("gain per neuron (BPS)", color=INK2, fontsize=13, labelpad=8)
ax.text(0.995, 0.97, "better", transform=ax.transAxes, ha="right", va="top", fontsize=12, color=BLUE, fontweight="bold")
ax.text(0.995, 0.03, "worse", transform=ax.transAxes, ha="right", va="bottom", fontsize=12, color=RED, fontweight="bold")

bx = np.array([b["x"] for b in bins]); bm = np.array([b["mean"] for b in bins]); bs = np.array([b["sem"] for b in bins])
bmed = np.array([b["median"] for b in bins])
az.axhline(0, color=INK, lw=1.4, zorder=2)
az.plot(bx, bmed, color=INK2, lw=1.8, ls=(0, (4, 3)), zorder=4)
az.scatter(bx, bmed, s=70, facecolor=SURFACE, edgecolor=INK2, linewidth=1.8, zorder=5)
az.errorbar(bx, bm, yerr=bs, color=BLUE, lw=2.8, marker="o", ms=10, mfc=BLUE, mec=SURFACE, mew=1.8, capsize=4, elinewidth=2.0, zorder=6)
az.set_ylim(-0.003, 0.026)
az.set_yticks([0, 0.01, 0.02]); az.set_yticklabels(["0", "+0.01", "+0.02"])
az.text(bx[-1] + 0.05, bm[-1], f"mean\n{bm[-1]:+.3f}", color=BLUE, fontsize=12.5, fontweight="bold", va="center", ha="left", zorder=7, linespacing=1.1)
az.text(bx[-1] + 0.05, bmed[-1] - 0.0045, f"median\n{bmed[-1]:+.3f}", color=INK2, fontsize=12.5, va="center", ha="left", zorder=7, linespacing=1.1)
az.text(bx[0] - 0.04, bm[0], f"mean {bm[0]:+.3f}", color=BLUE, fontsize=12.5, fontweight="bold", va="center", ha="right", zorder=7)
az.set_ylabel("average gain (BPS)", color=INK2, fontsize=13, labelpad=8)
az.set_xlabel("baseline BPS of the neuron (C′)   →   neurons that are predicted better", color=INK2, fontsize=13, labelpad=9)

fig.text(0.015, 0.975, "EKS helps most the neurons that are already well predicted", fontsize=19, color=INK, fontweight="bold", va="top")
fig.text(0.015, 0.925, f"Top: one dot per neuron ({n:,} neurons, 10 sessions).   Bottom: average gain in 10 groups of neurons, sorted by baseline BPS.",
         fontsize=12, color=INK2, va="top")
fig.text(0.97, 0.012, f"Colored dots: |gain| > {OUT} ({n_out_pos} better, {n_out_neg} worse; list in neuron_outliers.csv). {outside} neurons lie outside the top panel's view.",
         fontsize=10.5, color=INK2, ha="right", va="bottom")
fig.savefig(HERE / "neuron_trend.png", dpi=200, facecolor=SURFACE)
print("wrote", HERE / "neuron_trend.png")
print(f"n={n} spearman={rho:.3f} outliers>{OUT}: +{n_out_pos} / -{n_out_neg}; outside view: {outside}")
for i, b in enumerate(bins, 1):
    print(f"bin {i:2d} baseline {b['lo']:+.3f}..{b['hi']:+.3f} n={b['n']} mean {b['mean']:+.4f} ±{b['sem']:.4f} median {b['median']:+.4f} better {b['better']:.0%} worse {b['worse']:.0%}")
