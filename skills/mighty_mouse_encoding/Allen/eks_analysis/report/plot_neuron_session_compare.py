"""Figure for the README section "How much better is each variant than its base?".

Reads `neuron_better_counts.json` (made by `neuron_better_counts.py`) and writes `neuron_session_compare.png`.
Left panel : one dot per session of `test - base` test BPS (small vertical offsets only so the dots do not overlap), bar = mean.
Right panel: share of the pooled neurons that are worse / the same / better by more than `tol` BPS, centred on "same".
The p-values, ranges and median neuron differences are in the README table, not on the figure.
Run: python -I plot_neuron_session_compare.py   (numpy + matplotlib)
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory

HERE = Path(__file__).parent
J = json.loads((HERE / "neuron_better_counts.json").read_text())
C, TOL = J["contrasts"], J["tol"]

# reference palette (light surface): blue <-> red diverging pair, neutral gray midpoint
SURFACE, INK, INK2, GRID, BASE = "#ffffff", "#191919", "#555555", "#e7e7e7", "#c2c2c2"
BLUE, RED, GRAY = "#257de0", "#ec4647", "#d9d9d9"
plt.rcParams["font.family"] = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]

# (json index, main label, "vs" label). json order: 0 ensembling, 1 smoothing thr, 2 EKS total, 3 smoothing raw,
# 4 threshold on median, 5 threshold on smoothed, 6 drop2 vs ens_median thr, 7 eks_smooth thr vs drop2
GROUPS = [
    ("EKS", [(2, "EKS in total", "vs raw draw0 (C′)"),
             (1, "Kalman smoothing", "vs median of 3 seeds"),
             (3, "Kalman smoothing, no threshold", "vs median of 3 seeds, no threshold")]),
    ("Other changes", [(0, "Median of 3 seeds", "vs raw draw0 (C′)"),
                       (4, "0.7 threshold on the median", "vs no threshold"),
                       (5, "0.7 threshold on smoothed", "vs no threshold")]),
    ("Check: dead face keypoints", [(6, "Drop mouth + lowerlip", "vs median of 3 seeds"),
                                    (7, "Kalman smoothing", "vs median, both dropped")]),
]

rows, heads, y = [], [], 0.0
for g, (title, items) in enumerate(GROUPS):
    if g:
        y += 0.5
    heads.append((y, title)); y += 0.85
    for idx, big, small in items:
        rows.append((y, idx, big, small)); y += 1.05
ymax = y

fig = plt.figure(figsize=(13.5, 7.2), facecolor=SURFACE)
axL = fig.add_axes([0.275, 0.175, 0.310, 0.62], facecolor="none")
axR = fig.add_axes([0.760, 0.175, 0.225, 0.62], facecolor="none")
for ax in (axL, axR):
    ax.set_ylim(ymax - 0.45, -0.45)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.tick_params(axis="x", colors=INK2, labelsize=11.5, length=4, color=BASE)

# ---- left: one dot per session
axL.set_xlim(-0.008, 0.048)
axL.set_xticks([0, 0.01, 0.02, 0.03, 0.04])
axL.set_xticklabels(["0", "+0.01", "+0.02", "+0.03", "+0.04"])
axL.grid(axis="x", color=GRID, lw=0.9, zorder=0)
axL.axvline(0, color=INK, lw=1.3, zorder=1)
axL.set_xlabel("change in test BPS (per session)\n← worse        better →", color=INK2, fontsize=12, labelpad=8, linespacing=1.5)
OFFS = (-0.14, 0.0, 0.14)
band = blended_transform_factory(fig.transFigure, axL.transData)
for k, (y, idx, big, small) in enumerate(rows):          # alternating row bands behind labels, dots and bars; one dotted guide per row
    if k % 2 == 0:
        fig.add_artist(Rectangle((0.008, y - 0.52), 0.984, 1.04, transform=band, facecolor="#f5f5f5", edgecolor="none", zorder=-5))
    axL.plot([-0.008, 0.048], [y, y], color=BASE, lw=0.9, ls=(0, (1, 3)), zorder=0.5)
for y, idx, big, small in rows:
    r = C[idx]
    order = sorted(range(10), key=lambda i: r["session_diffs"][i])
    for rank, i in enumerate(order):                     # sorted values cycle through 3 vertical offsets: neighbours never overlap
        d = r["session_diffs"][i]
        axL.scatter(d, y + OFFS[rank % 3], s=70, color=BLUE if d >= 0 else RED, edgecolor=SURFACE, linewidth=1.2, zorder=3)
    axL.plot([r["session_mean_diff"]] * 2, [y - 0.42, y + 0.42], color=INK, lw=3.2, zorder=4, solid_capstyle="butt")
    axL.text(1.05, y, f"{r['session_mean_diff']:+.4f}", transform=axL.get_yaxis_transform(), ha="left", va="center",
             fontsize=13, color=INK, fontweight="bold")
    axL.text(1.37, y, f"{r['session_better']} of 10", transform=axL.get_yaxis_transform(), ha="left", va="center", fontsize=13, color=INK)
    axL.text(-0.04, y - 0.17, big, transform=axL.get_yaxis_transform(), ha="right", va="center", fontsize=13.5, color=INK,
             fontweight="bold" if idx == 2 else "normal")
    axL.text(-0.04, y + 0.27, small, transform=axL.get_yaxis_transform(), ha="right", va="center", fontsize=10.5, color=INK2)
for y, title in heads:
    axL.text(-0.04, y, title.upper(), transform=axL.get_yaxis_transform(), ha="right", va="center", fontsize=10.5,
             color=INK2, fontweight="bold")
for xt, t in ((1.05, "mean\nchange"), (1.37, "sessions\nbetter")):
    axL.text(xt, -0.62, t, transform=axL.get_yaxis_transform(), ha="left", va="bottom", fontsize=11.5, color=INK2, linespacing=1.15)

axL.text(-0.04, -0.62, "variant\n(compared with its base)", transform=axL.get_yaxis_transform(), ha="right", va="bottom", fontsize=11.5, color=INK2, linespacing=1.15)

# ---- right: neuron split, centred on "same"
n = C[0]["n"]
axR.set_xlim(-62, 62)
axR.set_xticks([])
axR.spines["bottom"].set_visible(False)
axR.axvline(0, color=BASE, lw=0.9, zorder=0)
H = 0.62
for y, idx, big, small in rows:
    r = C[idx]
    w, s, b = (100 * r[k] / r["n"] for k in ("worse", "tie", "better"))
    segs = [(-s / 2 - w, w, RED, f"{w:.0f}%", "#ffffff"), (-s / 2, s, GRAY, f"{s:.0f}%", INK), (s / 2, b, BLUE, f"{b:.0f}%", "#ffffff")]
    for x0, wd, col, txt, tc in segs:
        axR.barh(y, wd, left=x0, height=H, color=col, edgecolor=SURFACE, linewidth=1.8, zorder=2)
        axR.text(x0 + wd / 2, y, txt, ha="center", va="center", fontsize=13, color=tc, fontweight="bold", zorder=3)
axR.legend(handles=[Patch(facecolor=RED, label="worse"), Patch(facecolor=GRAY, label="same"), Patch(facecolor=BLUE, label="better")],
           loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=12, labelcolor=INK,
           handlelength=1.1, handleheight=1.0, columnspacing=1.6, handletextpad=0.5)
axR.set_xlabel(f"share of the {n:,} neurons\n(\"same\" = within ±{TOL} BPS)", color=INK2, fontsize=12, labelpad=8, linespacing=1.5)

fig.text(0.015, 0.965, "How much better is each variant than its base?", fontsize=19, color=INK, fontweight="bold", va="top")
fig.text(0.015, 0.905, "Left: each dot is one session, the black bar is the mean over 10 sessions.   Right: the same comparison, neuron by neuron.",
         fontsize=12, color=INK2, va="top")
fig.savefig(HERE / "neuron_session_compare.png", dpi=200, facecolor=SURFACE)
print("wrote", HERE / "neuron_session_compare.png")
