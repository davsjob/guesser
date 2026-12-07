"""Fig. 2: accuracy and local epistasis, 2 x 2, 180 x 175 mm.
A, B  MegaScale-S / MegaScale-D parity (scatter + KDE, y = x and +-1 kcal/mol, limits -3..6.5): the A/B code of
      8-seed ensemble, forward.
C, D  learned vs measured epistasis by Ca-Ca distance and per-protein ranking, from data/epistasis_fig_key_numbers.json and
      data/epistasis_fig_per_protein_ranking.csv (written by epistasis_numbers.py).
Usage: python fig2_accuracy_epistasis.py <pred_dir> <out_dir>"""
import sys, glob, json, numpy as np, pandas as pd, seaborn as sns
from cstyle import *
from matplotlib.lines import Line2D
from scipy import stats
PRED, OUT = sys.argv[1], sys.argv[2]
from figpaths import DATA as D
K = json.load(open(D + "epistasis_fig_key_numbers.json")); P = pd.read_csv(D + "epistasis_fig_per_protein_ranking.csv")
LIM = (-3, 6.5)
seeds = [pd.read_csv(f) for f in sorted(glob.glob(f"{PRED}/mega_test_predictions_S*.csv"))]
seeds = [d[d.direction == "Forward"].reset_index(drop=True) for d in seeds]; assert len(seeds) == 8
t = seeds[0][["true_ddg", "num_muts"]].copy(); t["mu"] = np.mean([d.pred_ddg.values for d in seeds], 0)


def distance(fig, ax):
    bins = list(K["bins"]); x = np.arange(len(bins))
    ax.axvspan(-0.5, 0.5, color="#F3EAF7", zorder=0, lw=0)
    y = np.array([K["bins"][b]["rho"] for b in bins]); ci = np.array([K["bins"][b]["rho_ci"] for b in bins])
    ax.vlines(x, ci[:, 0], ci[:, 1], color=PLUM, lw=1.4); ax.plot(x, y, "o", color=PLUM, ms=5.5, mec="white", mew=0.8, zorder=3)
    for xi, yi in zip(x, y): ax.text(xi + 0.12, yi, f"{yi:.2f}", va="center", fontsize=6.2, color=PLUM)
    ax.axhline(0, color=INK, lw=0.6); ax.set_xticks(x, [f"{b.replace(' Å', '')} Å\n$n$ = {K['bins'][b]['n']:,}" for b in bins])
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.1, 0.8); ax.grid(True, axis="y")
    ax.set_xlabel(r"$\mathrm{C}\alpha$–$\mathrm{C}\alpha$ distance of the two sites"); ax.set_ylabel(r"$\rho$, learned vs measured epistasis")
    title(ax, "Learned epistasis is local"); return y


def ranking(fig, ax, leg_out=False):
    ax.set_box_aspect(1)
    ax.plot([0, 1], [0, 1], ls="--", color=INK, lw=0.8); up = (P.full > P.addsum).values
    ax.scatter(P.addsum[up], P.full[up], s=18, color=PLUM, edgecolor="white", lw=0.6, zorder=3)
    ax.scatter(P.addsum[~up], P.full[~up], s=18, color=GREY, edgecolor="white", lw=0.6, zorder=3)
    ax.set_xlim(-0.03, 1); ax.set_ylim(-0.03, 1); ax.grid(True)
    ax.set_xlabel(r"$\rho$, sum of predicted singles"); ax.set_ylabel(r"$\rho$, double-mutant prediction")
    ax.text(0.04, 0.96, f"{K['per_protein_full_gt_add']}/{K['n_proteins']} proteins above $y = x$\nall doubles: {K['rank_full']:.2f} vs {K['rank_add_pred']:.2f}",
            transform=ax.transAxes, va="top", fontsize=6.2, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#D0D0D0", lw=0.6))
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=PLUM, mec="white", ms=5, label="direct prediction better"),
                       Line2D([], [], marker="o", ls="", color=GREY, mec="white", ms=5, label="additive ≥ direct")], fontsize=6, **(dict(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1) if leg_out else dict(loc="lower right")))
    title(ax, "Ranking double mutants per protein")


fig = plt.figure(figsize=(180 * MM, 175 * MM))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.42, wspace=0.38, left=0.085, right=0.98, top=0.955, bottom=0.075)
nums = {}
for j, (sub, name, col, cmap) in enumerate([(t[t.num_muts == 1], "MegaScale-S", "#2B5C8F", "Blues"), (t[t.num_muts >= 2], "MegaScale-D", "#7B4397", "Purples")]):
    ax = fig.add_subplot(gs[0, j]); x, y = sub.true_ddg.values, sub.mu.values
    ax.scatter(x, y, s=2.0, color=col, alpha=0.18, rasterized=True, zorder=1, lw=0)
    sns.kdeplot(x=x, y=y, ax=ax, cmap=cmap, levels=7, thresh=0.04, alpha=0.75, zorder=2, linewidths=0.8)
    ax.plot([-6, 8], [-6, 8], c="#333333", lw=0.9, ls="--", zorder=3)
    for o in (1, -1): ax.plot([-6, 8], [-6 + o, 8 + o], c="#666666", lw=0.6, ls=":", zorder=3)
    ax.set_xlim(LIM); ax.set_ylim(LIM); ax.set_aspect("equal"); ax.set_xticks(range(-2, 7, 2)); ax.set_yticks(range(-2, 7, 2))
    r, rho, mae = stats.pearsonr(x, y)[0], stats.spearmanr(x, y)[0], np.abs(x - y).mean(); nums[name] = (round(r, 3), round(rho, 3), round(mae, 3), len(x))
    ax.text(0.04, 0.96, f"$r = {r:.3f}$\n$\\rho = {rho:.3f}$\nMAE = {mae:.3f}\n$n = {len(x):,}$".replace(",", "{,}"),
            transform=ax.transAxes, va="top", fontsize=6.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#D0D0D0", lw=0.6), zorder=5)
    title(ax, name)
    ax.set_xlabel("Experimental ΔΔG (kcal mol$^{-1}$)"); ax.set_ylabel("Predicted ΔΔG (kcal mol$^{-1}$)")
    letter(fig, ax, "AB"[j], 0.45)
ax = fig.add_subplot(gs[1, 0]); y = distance(fig, ax); letter(fig, ax, "C", 0.45)
ax = fig.add_subplot(gs[1, 1]); ranking(fig, ax); letter(fig, ax, "D", 0.45)
import ncs_check; ncs_check.save_exact(fig, f"{OUT}/fig2_accuracy_epistasis", "fig2_accuracy_epistasis")   # final: exact 180 mm, no tight crop
print(nums, [round(v, 2) for v in y], [[round(c, 2) for c in K["bins"][b]["rho_ci"]] for b in K["bins"]], [K["bins"][b]["n"] for b in K["bins"]],
      K["per_protein_full_gt_add"], K["n_proteins"], round(K["rank_full"], 2), round(K["rank_add_pred"], 2))
