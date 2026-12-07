"""Fig. 3: calibration and error rejection on the MegaScale test set, one row (A-C), 180 x 68 mm.
Singles (blue, num_muts == 1) and doubles (purple, num_muts == 2) in the same axes, 8-seed ensemble, forward:
  A error-based calibration (sigma_e x s*, s* = 1.708 fitted on MegaScale-val; raw sigma_e faint dotted; ENCE in legend)
  B MAE of kept predictions (remove by sigma_e over the whole set: solid; within bins of predicted ddG: dashed; random, oracle)
  C Pearson r of kept predictions (same rules; grey dashed = all predictions)
Curves: audits/binned_selective_prediction/coverage_curves.csv.
Usage: python fig3_calibration_rejection.py <pred_dir> <coverage_curves.csv> <out_dir>"""
import sys, glob, json, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.image as mpimg
mpl.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import pearsonr, spearmanr
PRED, CC, OUT = sys.argv[1:4]; S_E = 1.708
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                     "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "grid.linewidth": 0.4, "grid.alpha": 0.5, "grid.linestyle": ":"})
COL = {"singles": ("#2B5C8F", "#8DB4DC"), "doubles": ("#7B4397", "#C9A6DA")}; INK, RAND, ORC = "#2B2B2B", "#7F8C8D", "#555555"
SIG, ERR, MUT, C_MU = "#2B5C8F", "#7A7A7A", "#D7303A", "#B9BEC4"
UNIT = "kcal mol$^{-1}$"; MM = 1 / 25.4; nums = {}
# ---------------------------------------------------------------- data
seeds = [pd.read_csv(f) for f in sorted(glob.glob(f"{PRED}/mega_test_predictions_S*.csv"))]
seeds = [d[d.direction == "Forward"].reset_index(drop=True) for d in seeds]; assert len(seeds) == 8
st = lambda c: np.stack([s[c].values for s in seeds])
v, a, b = np.maximum(st("v"), 1e-6), np.maximum(st("alpha"), 1 + 1e-6), st("beta")
t = seeds[0][["true_ddg", "num_muts"]].copy(); t["mu"] = st("pred_ddg").mean(0); t["se"] = np.sqrt((b / (v * (a - 1))).mean(0))
cc = pd.read_csv(CC)


def calib(u, err, nb=10):
    q = pd.qcut(u, nb, labels=False, duplicates="drop"); rmv, rmse = [], []
    for kk in sorted(np.unique(q)):
        m = q == kk; rmv.append(np.sqrt(np.mean(u[m] ** 2))); rmse.append(np.sqrt(np.mean(err[m] ** 2)))
    rmv, rmse = np.array(rmv), np.array(rmse); return rmv, rmse, np.mean(np.abs(rmv - rmse) / rmv)


fig = plt.figure(figsize=(180 * MM, 68 * MM))
outer = fig.add_gridspec(1, 1, left=0.075, right=0.975, top=0.90, bottom=0.28)
def letter(ax, s, dx=0.42, dy=0.12):
    fig.canvas.draw(); p = ax.get_position()
    fig.text(p.x0 - dx / fig.get_figwidth(), p.y1 + dy / fig.get_figheight(), s, fontsize=9, fontweight="bold", va="bottom")
def title(ax, s, pad=4): ax.set_title(s, loc="left", fontsize=7.5, pad=pad)

# ---------------------------------------------------------------- row 1: calibration and rejection, singles + doubles
r1 = outer[0].subgridspec(1, 3, wspace=0.42, width_ratios=[1, 1.1, 1.1])
axA, axB, axC = [fig.add_subplot(r1[j]) for j in range(3)]
axA.plot([0, 2], [0, 2], ls="--", c=INK, lw=0.8); axA.text(1.62, 1.84, "$y = x$", fontsize=6, color=INK, ha="right")
for setn, mk, d in [("singles", "o", t[t.num_muts == 1]), ("doubles", "s", t[t.num_muts == 2])]:
    deep, light = COL[setn]; err = (d.true_ddg - d.mu).values; lab = setn.capitalize()
    for u, c, ls, lw, ms, name in [(d.se.values, light, ":", 0.9, 2.2, r"raw $\sigma_e$"), (S_E * d.se.values, deep, "-", 1.2, 2.8, r"$\sigma_e$ × 1.71")]:
        rmv, rmse, e = calib(u, err); nums[f"ENCE {setn}, {'raw' if 'raw' in name else 'scaled'}"] = round(float(e), 3)
        axA.plot(rmv, rmse, ls=ls, marker=mk, c=c, ms=ms, lw=lw, label=f"{lab}, {name}: ENCE {e:.2f}", zorder=3 if ls == "-" else 2)
    c_ = cc[cc.set == setn]; get = lambda rule: c_[c_.rule == rule].sort_values("coverage")
    for rule, kw in [("oracle", dict(ls=":", c=ORC, lw=1.0)), ("random", dict(ls="--", c=RAND, lw=0.8)),
                     ("sigma_within_bin", dict(ls="--", c=deep, lw=1.2, marker=mk, ms=2.8, markevery=3, mfc="white", mew=0.9)),
                     ("sigma_global", dict(ls="-", c=deep, lw=1.3, marker=mk, ms=2.6, markevery=3))]:
        g = get(rule); axB.plot(g.coverage * 100, g.mae, **kw)
    for rule, kw in [("sigma_within_bin", dict(ls="--", c=deep, lw=1.2, marker=mk, ms=2.8, markevery=3, mfc="white", mew=0.9)),
                     ("sigma_global", dict(ls="-", c=deep, lw=1.3, marker=mk, ms=2.6, markevery=3))]:
        g = get(rule); axC.plot(g.coverage * 100, g.pearson, **kw)
    full = get("sigma_global").pearson.iloc[-1]; axC.axhline(full, c=RAND, lw=0.8, ls="--")
    gg = get("sigma_global"); nums[f"{setn} MAE all / 10% kept"] = (round(float(gg.mae.iloc[-1]), 3), round(float(gg.mae.iloc[0]), 3))
    nums[f"{setn} Pearson all"] = round(float(full), 3)
axA.set_xlim(0, 2); axA.set_ylim(0, 2); axA.set_yticks(np.arange(0, 2.01, 0.5)); axA.set_xticks(np.arange(0, 2.01, 0.5)); axA.set_aspect("equal"); axA.set_anchor("N"); axA.grid(True)   # final: top-aligned with B, C
axA.set_xlabel(f"Predicted uncertainty, RMV ({UNIT})"); axA.set_ylabel(f"Observed RMSE ({UNIT})")
axA.legend(loc="lower right", bbox_to_anchor=(1.08, -0.02), frameon=False, fontsize=5.4, handlelength=1.6, labelspacing=0.2, handletextpad=0.4)
title(axA, "Error-based calibration")
axB.set_xlim(100, 10); axB.set_ylim(0, 0.9); axB.grid(True); axB.set_xlabel("Predictions kept (%)"); axB.set_ylabel(f"MAE of kept ({UNIT})")
title(axB, "Error rejection")
axC.set_xlim(100, 10); axC.set_ylim(0, 1); axC.grid(True); axC.set_xlabel("Predictions kept (%)"); axC.set_ylabel("Pearson r of kept")
title(axC, "Ranking of the kept set")
H = [Line2D([], [], c=COL["singles"][0], lw=1.3, marker="o", ms=2.6, label="singles"),
     Line2D([], [], c=COL["doubles"][0], lw=1.3, marker="s", ms=2.6, label="doubles"),
     Line2D([], [], c="#333333", ls="-", lw=1.3, label=r"remove by $\sigma_e$, whole set"),
     Line2D([], [], c="#333333", ls="--", marker="o", ms=2.8, mfc="white", mew=0.9, lw=1.2, label=r"remove by $\sigma_e$, within bins of predicted ΔΔG"),
     Line2D([], [], c=RAND, ls="--", lw=0.8, label="random (B) / all predictions (C)"), Line2D([], [], c=ORC, ls=":", lw=1.0, label="oracle (B)")]
fig.canvas.draw(); pB, pC = axB.get_position(), axC.get_position()
fig.legend(handles=H, loc="upper center", ncol=3, bbox_to_anchor=((pB.x0 + pC.x1) / 2, pB.y0 - 0.125), frameon=False, fontsize=5.8,
           handlelength=2.6, columnspacing=1.2, labelspacing=0.3)
for ax_, s in zip((axA, axB, axC), "ABC"): letter(ax_, s, 0.45 if s == "A" else 0.42)

import ncs_check; ncs_check.save_exact(fig, f"{OUT}/fig3_calibration_rejection", "fig3_calibration_rejection")
print(json.dumps(nums, indent=1)); json.dump(nums, open(f"{OUT}/data/fig3_numbers.json", "w"), indent=1)
