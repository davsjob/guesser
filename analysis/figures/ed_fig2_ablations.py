"""Extended Data Fig. 2: component ablations. Change in Pearson r vs the full model on each benchmark (mean of
the ablation runs, seeds 42-45; values typed in from the ablation table). Error bars: +-1 seed SD of the full model on
that set; open markers = change smaller than that SD.
Usage: python ed_fig2_ablations.py <out_dir>"""
import sys, numpy as np
from ed_style import *
from matplotlib.lines import Line2D
OUT = sys.argv[1]
SETS = ["MegaScale-S", "MegaScale-D", "FireProt-HF", "PTMUL-D"]
FULL = {"MegaScale-S": (0.693, 0.005), "MegaScale-D": (0.529, 0.017), "FireProt-HF": (0.537, 0.019), "PTMUL-D": (0.380, 0.079)}
ABL = {"No MadraX features": [0.563, 0.236, 0.380, 0.054], "Singles only": [0.685, 0.423, 0.515, 0.253],
       "MadraX features only": [0.665, 0.511, 0.501, 0.289], "No physics module": [0.691, 0.504, 0.542, 0.391],
       "No epistasis module": [0.693, 0.517, 0.538, 0.415]}
COL = {"MegaScale-S": "#2B5C8F", "MegaScale-D": "#7B4397", "FireProt-HF": "#2A9D8F", "PTMUL-D": "#C0762B"}
MK = {"MegaScale-S": "o", "MegaScale-D": "s", "FireProt-HF": "^", "PTMUL-D": "D"}
fig = plt.figure(figsize=(120 * MM, 80 * MM)); ax = fig.add_axes([0.25, 0.33, 0.71, 0.60])
an = list(ABL); yy = np.arange(len(an))
for i in yy[::2]: ax.axhspan(i - 0.45, i + 0.45, color="#F2F4F7", lw=0, zorder=0)
for k, s in enumerate(SETS):
    full, sd = FULL[s]; d = np.array([ABL[n][k] for n in an]) - full; y = yy + (k - 1.5) * 0.17
    ax.errorbar(d, y, xerr=sd, fmt="none", ecolor=COL[s], elinewidth=0.7, capsize=1.3, alpha=0.75, zorder=2)
    inside = np.abs(d) < sd
    ax.scatter(d[~inside], y[~inside], s=15, marker=MK[s], color=COL[s], edgecolor="white", lw=0.4, zorder=3)
    ax.scatter(d[inside], y[inside], s=15, marker=MK[s], facecolor="white", edgecolor=COL[s], lw=0.8, zorder=3)
ax.axvline(0, color=INK, lw=0.7); ax.set_yticks(yy, an); ax.set_ylim(len(an) - 0.5, -0.5); ax.set_xlim(-0.43, 0.14)
ax.grid(True, axis="x"); ax.set_xlabel("Change in Pearson r vs full model"); title(ax, "Component ablations")
h = [Line2D([], [], marker=MK[s], ls="", color=COL[s], mec="white", ms=4.5, label=f"{s} (±{FULL[s][1]:.3f})") for s in SETS]
h += [Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", mew=0.8, ms=4.5, label="within ±1 seed SD")]
ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.005), bbox_transform=fig.transFigure, ncol=2, fontsize=6, handletextpad=0.2, columnspacing=1.0,
          title="error bars: ±1 seed SD of the full model", title_fontsize=5.8)
save(fig, OUT, "ed_fig2_ablations")
