"""Extended Data Fig. 5: protein- and position-level diagnostics on MegaScale-S.
A  mean sigma_e per protein vs per-protein Pearson r (>= 15 test singles; deepdive_protein_flagging/per_protein_N15.csv;
   r = -0.36, p = 0.057, 28 proteins).
B  per-protein Spearman rho of per-position MAE against per-position sigma_e, site baseline g0 and substitution part g - g0
   (mutation IG of log sigma_e, singles), 28 proteins (data/positional_g0_vs_mae.csv, recompute_numbers.py).
C  2K5H: per-position sigma_e and MAE along the sequence (62 positions), with the secondary-structure (2k5h.pdb HELIX/SHEET)
   and burial (1 - RSA) strip above. The strip shares C's x axis (positions 0.5-62.5).
Usage: python ed_fig5_position_protein_diagnostics.py <out_dir>"""
import sys, numpy as np, pandas as pd, matplotlib as mpl
from ed_style import *
from figpaths import PDB_2K5H
from scipy.stats import pearsonr, spearmanr
OUT = sys.argv[1]; D = DATA
pp = pd.read_csv(A3 + "deepdive_protein_flagging/per_protein_N15.csv"); pp = pp[pp.set == "MegaScale test singles"]
g0 = pd.read_csv(D + "positional_g0_vs_mae.csv"); k = pd.read_csv(D + "positional_2k5h_intra.csv")
ERR, GREY = "#7A7A7A", "#9A9A9A"
fig = plt.figure(figsize=(180 * MM, 128 * MM))
gs0 = fig.add_gridspec(2, 1, height_ratios=[1.45, 1.02], hspace=0.42, left=0.085, right=0.975, top=0.93, bottom=0.085)
gsb = gs0[1].subgridspec(2, 1, height_ratios=[0.12, 0.9], hspace=0.12)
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
# ---- C (create first, so the strip can share its x axis)
axC = fig.add_subplot(gsb[1]); axS = fig.add_subplot(gsb[0], sharex=axC)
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
# strip: secondary structure (PDB HELIX/SHEET records) and burial (1 - RSA)
OFF = int((k.resi_pdb - k.pos).iloc[0]); ss = {}
for line in open(PDB_2K5H):
    if line.startswith("HELIX"): ss.update({rr - OFF: "H" for rr in range(int(line[21:25]), int(line[33:37]) + 1)})
    if line.startswith("SHEET"): ss.update({rr - OFF: "E" for rr in range(int(line[22:26]), int(line[33:37]) + 1)})
bur = (1 - k.rsa.clip(0, 1)).values
axS.imshow(bur[None, :], aspect="auto", cmap="Greys", vmin=0, vmax=1.3, extent=(XL[0], XL[1], -0.5, 0.15))
runs = []; cur = None
for p_ in k.pos:
    t = ss.get(p_)
    if cur and cur[0] == t and cur[2] == p_ - 1: cur[2] = p_
    else:
        if cur and cur[0]: runs.append(cur)
        cur = [t, p_, p_]
if cur and cur[0]: runs.append(cur)
for t, a, b_ in runs:
    if t == "H": axS.add_patch(mpl.patches.FancyBboxPatch((a - 0.4, 0.3), b_ - a + 0.8, 0.5, boxstyle="round,pad=0,rounding_size=0.25", fc="#D98C8C", ec="#8C3B3B", lw=0.5))
    else: axS.add_patch(mpl.patches.FancyArrow(a - 0.4, 0.55, b_ - a + 0.8, 0, width=0.28, head_width=0.55, head_length=min(1.0, b_ - a + 0.8), length_includes_head=True, fc="#E8C46A", ec="#8C6D1F", lw=0.5))
axS.plot(XL, [0.55, 0.55], c="#9A9A9A", lw=0.5, zorder=0)
axS.add_patch(mpl.patches.Rectangle((XL[0], -0.5), XL[1] - XL[0], 0.65, fc="none", ec="#B0B0B0", lw=0.4))   # frame: exposed end residues (burial 0) stay visible as white cells
axS.set_xlim(*XL); axS.set_ylim(-0.5, 1.0); axS.axis("off")
axS.text(-0.005, 0.55, "helix / strand", transform=axS.get_yaxis_transform(), ha="right", va="center", fontsize=5.8, color="#555555")
axS.text(-0.005, -0.18, "burial", transform=axS.get_yaxis_transform(), ha="right", va="center", fontsize=5.8, color="#555555")
title(axS, "2K5H along the sequence (62 positions)", pad=3); letter(fig, axS, "C", 0.45, 0.12)
fig.canvas.draw(); pS, pC = axS.get_position(), axC.get_position()
out["strip_vs_C"] = dict(xlim_strip=list(axS.get_xlim()), xlim_C=list(axC.get_xlim()), x0_diff_mm=round((pS.x0 - pC.x0) * 180, 4), x1_diff_mm=round((pS.x1 - pC.x1) * 180, 4), ss_runs=runs)
save(fig, OUT, "ed_fig5_position_protein_diagnostics"); print(out)
import json; json.dump(out, open(D + "ed5_numbers.json", "w"), indent=1, default=str)
