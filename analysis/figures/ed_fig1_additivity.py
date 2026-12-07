"""Extended Data Fig. 1: A experimental additivity of MegaScale test double mutants (ddG_AB vs ddG_A + ddG_B,
measured); B learned vs measured non-additivity (E_calc vs E_exp). Inputs: attribution megascale_test/tables/
epistasis_per_variant.csv and data/epistasis_fig_key_numbers.json (epistasis_numbers.py).
Usage: python ed_fig1_additivity.py <out_dir>"""
import sys, json, numpy as np, pandas as pd, matplotlib as mpl
from ed_style import *
from scipy.stats import gaussian_kde, spearmanr
OUT = sys.argv[1]
R = A3 + "megascale_test/tables/"; K = json.load(open(DATA + "epistasis_fig_key_numbers.json"))
d = pd.read_csv(R + "epistasis_per_variant.csv").dropna(subset=["E_exp", "E_pred"])
def density(ax, x, y, lx, ly, col, light):
    ax.scatter(x, y, s=1.6, color=col, alpha=0.12, lw=0, rasterized=True, zorder=1)
    xx, yy = np.mgrid[lx[0]:lx[1]:200j, ly[0]:ly[1]:200j]
    zz = gaussian_kde(np.vstack([x, y]), bw_method=0.2)(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    lv = np.quantile(zz[zz > zz.max() * 0.03], [0.25, 0.55, 0.8, 0.94])
    ax.contour(xx, yy, zz, levels=lv, colors="white", linewidths=1.4, alpha=0.95, zorder=2)
    ax.contour(xx, yy, zz, levels=lv, cmap=mpl.colors.LinearSegmentedColormap.from_list("c", [light, col]), linewidths=0.7, zorder=3)
    ax.set_xlim(*lx); ax.set_ylim(*ly); ax.set_box_aspect(1); ax.grid(True)
def box(ax, lines):
    ax.text(0.04, 0.96, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=6.3, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#D0D0D0", lw=0.6), zorder=5)
fig, axs = plt.subplots(1, 2, figsize=(180 * MM, 88 * MM), gridspec_kw=dict(wspace=0.38, left=0.09, right=0.97, top=0.90, bottom=0.14))
ax = axs[0]; density(ax, d.add_exp.values, d.true_ddg.values, (-2.5, 9.0), (-2.5, 7.0), "#4A5568", "#D5DAE1")
rho_add = spearmanr(d.true_ddg, d.add_exp)[0]
ax.plot([-2.5, 7.0], [-2.5, 7.0], ls="--", color=INK, lw=0.8, zorder=4); box(ax, [f"$\\rho = {rho_add:.2f}$"])
ax.set_xlabel(r"$\Delta\Delta G_{A} + \Delta\Delta G_{B}$, measured (" + UNIT + ")"); ax.set_ylabel(r"$\Delta\Delta G_{AB}$, measured (" + UNIT + ")")
title(ax, "Experimental additivity"); letter(fig, ax, "A", 0.45)
ax = axs[1]; density(ax, d.E_exp.values, d.E_pred.values, (-5.0, 2.5), (-4.0, 2.5), PLUM, "#E4D2EE")
ax.axhline(0, color="#8A8F96", lw=0.5); ax.axvline(0, color="#8A8F96", lw=0.5); ax.plot([-4, 2.5], [-4, 2.5], ls="--", color=INK, lw=0.8, zorder=4)
box(ax, [f"$\\rho = {K['rho_all']:.2f}$", f"$n = {K['n']:,}$".replace(",", "{,}")])
ax.set_xlabel(r"$E_\mathrm{exp}$ (" + UNIT + ")"); ax.set_ylabel(r"$E_\mathrm{calc}$ (" + UNIT + ")"); title(ax, "Learned non-additivity"); letter(fig, ax, "B", 0.45)
print("rho additivity", round(rho_add, 3), "rho E", round(K["rho_all"], 3), "n", K["n"], "rows", len(d))
save(fig, OUT, "ed_fig1_additivity")
