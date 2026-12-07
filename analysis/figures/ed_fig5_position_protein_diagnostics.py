"""Extended Data Fig. 5: protein- and position-level diagnostics on MegaScale-S.
A  mean sigma_e per protein vs per-protein Pearson r (>= 15 test singles; deepdive_protein_flagging/per_protein_N15.csv;
   r = -0.36, p = 0.057, 28 proteins).
B  per-protein Spearman rho of per-position MAE against per-position sigma_e, site baseline g0 and substitution part g - g0
   (mutation IG of log sigma_e, singles), 28 proteins (data/positional_g0_vs_mae.csv, recompute_numbers.py).
C  2K5H: per-position sigma_e and MAE along the sequence (62 positions; 3-residue rolling mean, min-max scaled).
Usage: python ed_fig5_position_protein_diagnostics.py <out_dir>"""
import sys, numpy as np, pandas as pd, matplotlib as mpl
from ed_style import *
from scipy.stats import pearsonr, spearmanr
OUT = sys.argv[1]; D = DATA
pp = pd.read_csv(A3 + "deepdive_protein_flagging/per_protein_N15.csv"); pp = pp[pp.set == "MegaScale test singles"]
g0 = pd.read_csv(D + "positional_g0_vs_mae.csv"); k = pd.read_csv(D + "positional_2k5h_intra.csv")
ERR, GREY = "#7A7A7A", "#9A9A9A"
fig = plt.figure(figsize=(180 * MM, 128 * MM))
gs0 = fig.add_gridspec(2, 1, height_ratios=[1.45, 1.02], hspace=0.42, left=0.085, right=0.975, top=0.93, bottom=0.085)
r1 = gs0[0].subgridspec(1, 2, width_ratios=[1.25, 1], wspace=0.32); out = {}
# ---- A
ax = fig.add_subplot(r1[0]); x, y = pp.sigma_intra.values, pp.r.values; r, p = pearsonr(x, y)
ax.scatter(x, y, s=14, c=SIG, marker="o", edgecolor="white", lw=0.5, zorder=3)
b = np.polyfit(x, y, 1); xx = np.array([x.min(), x.max()]); ax.plot(xx, np.polyval(b, xx), c=SIG, lw=1.0, ls="--", zorder=2)
ax.text(0.97, 0.96, f"r = {r:.2f}, p = {p:.3f}\n{len(pp)} proteins".replace("-", "−"), transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color="#333333")
ax.set_ylim(-0.2, 1.0); ax.grid(True); ax.set_xlabel(r"Mean $\sigma_e$ per protein (" + UNIT + ")"); ax.set_ylabel("Per-protein Pearson r")
title(ax, "MegaScale-S: protein flagging"); letter(fig, ax, "A", 0.45); out["A"] = dict(r=round(r, 3), p=round(p, 4), n=len(pp))
# ---- B
ax = fig.add_subplot(r1[1]); cols = [("rho_sigma", "σ$_e$", SIG), ("rho_g0", "site\ng$_0$", "#8C8C8C"), ("rho_gm", "subst.\ng − g$_0$", SIGMA)]
for i, (c, l, colr) in enumerate(cols):
    v = g0[c].values; ax.boxplot(v, positions=[i], widths=0.55, showfliers=False, patch_artist=True, boxprops=dict(facecolor="white", edgecolor=colr, lw=0.8),
                                 medianprops=dict(color=colr, lw=1.3), whiskerprops=dict(color=colr, lw=0.7), capprops=dict(color=colr, lw=0.7))
    ax.scatter(i + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, s=6, color=colr, lw=0, alpha=0.8, zorder=3)
    ax.text(i, 1.12, f"median {np.median(v) + 0:.2f}".replace("-0.00", "0.00").replace("-", "−") + f"\n{(v > 0).sum()}/{len(v)} > 0", ha="center", va="top", fontsize=5.8)
    out.setdefault("B", {})[c] = [round(float(np.median(v)), 3), int((v > 0).sum())]
ax.axhline(0, c="k", lw=0.5); ax.set_xticks(range(3), [c[1] for c in cols], fontsize=6.4); ax.set_ylim(-0.6, 1.15); ax.set_yticks(np.arange(-0.5, 1.01, 0.5))
ax.set_ylabel("ρ per protein, per-position\nuncertainty vs MAE"); title(ax, f"Positional link, {len(g0)} MegaScale-S proteins"); letter(fig, ax, "B", 0.6)
# ---- C
axC = fig.add_subplot(gs0[1])
mm = lambda x: (x - x.min()) / (x.max() - x.min()); sm = lambda x: x.rolling(3, center=True, min_periods=1).mean()
ys, ye = mm(sm(k.sigma)), mm(sm(k.mae))
axC.fill_between(k.pos, ys, ye, color="#E3ECF6", lw=0, zorder=0)
axC.plot(k.pos, ys, "-o", c=SIG, ms=2.4, lw=1.2, label=r"uncertainty $\sigma_e$"); axC.plot(k.pos, ye, "-s", c=ERR, ms=2.2, lw=1.1, label="prediction error (MAE)")
rC, rhoC = pearsonr(k.sigma, k.mae)[0], spearmanr(k.sigma, k.mae)[0]; out["C"] = dict(n_pos=len(k), r=round(rC, 3), rho=round(rhoC, 3))
XL = (k.pos.min() - 0.5, k.pos.max() + 0.5)
axC.set_xlim(*XL); axC.set_ylim(-0.03, 1.12); axC.set_yticks([0, 0.5, 1]); axC.set_xticks([1, 10, 20, 30, 40, 50, 62])
axC.set_xlabel("Sequence position (2K5H)"); axC.set_ylabel("Relative value\n(per position, 0–1)")
axC.legend(loc="upper left", ncol=2, frameon=False, bbox_to_anchor=(0.0, 1.06), handlelength=1.6)
axC.text(1.0, 1.04, f"Pearson r = {rC:.2f}, Spearman ρ = {rhoC:.2f} (unsmoothed)", transform=axC.transAxes, ha="right", va="top", fontsize=6.5)
title(axC, "2K5H along the sequence (62 positions)", pad=12); letter(fig, axC, "C", 0.45, 0.12)
save(fig, OUT, "ed_fig5_position_protein_diagnostics"); print(out)
import json; json.dump(out, open(D + "ed5_numbers.json", "w"), indent=1, default=str)
