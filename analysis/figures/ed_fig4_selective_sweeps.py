"""Extended Data Fig. 4: selective prediction within bins, and the selection threshold sweeps.
Row 1 (A-B): MAE reduction at 50% kept within each bin of predicted ddG when the 50% highest-sigma_e predictions of the
  bin are removed; 95% protein-cluster bootstrap CI (audits/binned_selective_prediction/per_bin.csv).
Rows 2-3 (C-F): C/E % not neutral among the most confident predicted-neutral calls vs fraction kept; D/F % destabilizing
  among the top-k predicted-stabilizing picks per protein (data/figure_selection_numbers.csv, fig_selection_data.py).
Usage: python ed_fig4_selective_sweeps.py <per_bin.csv> <figure_selection_numbers.csv> <out_dir>"""
import sys, ast, numpy as np, pandas as pd
from ed_style import *
from matplotlib.lines import Line2D
pb = pd.read_csv(sys.argv[1]); r = pd.read_csv(sys.argv[2]); OUT = sys.argv[3]
NAMES = {"<=-0.5": "≤ −0.5", "-0.5..0.5": "−0.5 to 0.5", "0.5..1.5": "0.5 to 1.5", "1.5..3": "1.5 to 3", ">3": "> 3"}
COL = {"MS-S": "#2B5C8F", "FireProt-HF": "#2A9D8F"}; MK = {"MS-S": "o", "FireProt-HF": "^"}
LAB = {"MS-S": "MegaScale-S", "FireProt-HF": "FireProt-HF"}; C_BASE = "#7F8C8D"
fig = plt.figure(figsize=(180 * MM, 178 * MM))
outer = fig.add_gridspec(2, 1, height_ratios=[1, 2.05], hspace=0.48, left=0.085, right=0.98, top=0.94, bottom=0.10)
top = outer[0].subgridspec(1, 2, wspace=0.08); bot = outer[1].subgridspec(2, 2, hspace=0.52, wspace=0.30)
# ---- A-B per bin
axA = fig.add_subplot(top[0]); axB = fig.add_subplot(top[1], sharey=axA); out = {}
for ax, (setn, lab, col) in zip([axA, axB], [("singles", "Single mutants (MegaScale-S)", SIG), ("doubles", "Double mutants (MegaScale-D)", PLUM)]):
    p = pb[pb.set == setn].reset_index(drop=True); x = np.arange(len(p))
    v = p.reldrop50_sigma.values * 100; ci = np.array([ast.literal_eval(s) for s in p.reldrop50_sigma_ci]) * 100
    ax.bar(x, v, 0.58, color=col, edgecolor="black", lw=0.4, zorder=2)
    ax.errorbar(x, v, yerr=[v - ci[:, 0], ci[:, 1] - v], fmt="none", ecolor="black", elinewidth=0.6, capsize=1.6, zorder=3)
    for xi, vi, hi in zip(x, v, ci[:, 1]): ax.text(xi, max(hi, 0) + 1.2, f"{vi:.0f}%".replace("-", "−"), ha="center", va="bottom", fontsize=6.2)
    ax.axhline(0, c="black", lw=0.6); ax.grid(True, axis="y"); ax.set_axisbelow(True)
    ax.set_xticks(x, [NAMES.get(b, b) + f"\n$n$ = {n:,}" for b, n in zip(p.bin, p.n)], fontsize=6.2)
    ax.set_xlabel(f"Bin of predicted ΔΔG ({UNIT})"); title(ax, lab); out[setn] = dict(zip(p.bin, v.round(1)))
axA.set_ylabel("MAE reduction at 50% kept (%)"); axA.set_ylim(-25, 50); axB.tick_params(labelleft=False)
# ---- C-F selection sweeps
axs = np.array([[fig.add_subplot(bot[i, j]) for j in range(2)] for i in range(2)])
for i, s in enumerate(["MS-S", "FireProt-HF"]):
    col, mk = COL[s], MK[s]
    ax = axs[i, 0]; a = r[(r.panel == "a") & (r.set == s)]
    ax.axhline(a.all_called.iloc[0] * 100, c="#555555", ls=":", lw=1.0)
    for rule, kw in [("smallest |μ|", dict(c=C_BASE, ls="--", mfc="white", mec=C_BASE)), ("P(neutral)", dict(c=col, ls="-", mfc=col, mec=col))]:
        g = a[a.rule == rule].sort_values("x")
        ax.fill_between(g.x * 100, g.lo * 100, g.hi * 100, color=kw["c"], alpha=0.15, lw=0)
        ax.plot(g.x * 100, g.value * 100, marker=mk, ms=3.2, mew=0.9, lw=1.2, **kw)
    ax.set_xlim(8, 52); ax.set_xticks([10, 20, 30, 40, 50]); ax.set_ylim(0, None); ax.grid(True)
    ax.set_ylabel("Not neutral in experiment (%)"); title(ax, f"{LAB[s]} (n = {int(a.n.iloc[0]):,} predicted neutral)")
    ax = axs[i, 1]; b = r[(r.panel == "b") & (r.set == s) & (r.metric == "destab")]
    ks = sorted(b.x.unique()); xp = np.arange(len(ks))
    for off, (rule, kw) in zip((-0.12, 0.12), [("lowest μ", dict(c=C_BASE, ls="--", mfc="white", mec=C_BASE)), ("P(ΔΔG < 0)", dict(c=col, ls="-", mfc=col, mec=col))]):
        g = b[b.rule == rule].set_index("x").loc[ks]
        ax.errorbar(xp + off, g.value * 100, yerr=[(g.value - g.lo) * 100, (g.hi - g.value) * 100], fmt="none", ecolor=kw["c"], elinewidth=0.7, capsize=1.6)
        ax.plot(xp + off, g.value * 100, marker=mk, ms=3.4, mew=0.9, lw=1.1, **kw)
    nu = b[b.rule == "lowest μ"].set_index("x").loc[ks].n_units.astype(int)
    ax.set_xticks(xp, [f"{int(k)}\n{n}" for k, n in zip(ks, nu)], fontsize=6.2)
    ax.set_xlim(-0.5, len(ks) - 0.5); ax.set_ylim(0, None); ax.grid(True)
    ax.set_ylabel("Destabilizing picks (%)"); title(ax, LAB[s])
    ax.text(-0.02, -0.06, "k\nproteins", transform=ax.transAxes, ha="right", va="top", fontsize=5.6, color="#555555")
axs[1, 0].set_xlabel("Predicted-neutral calls kept (%)"); axs[1, 1].set_xlabel("Picks per protein (top k)", labelpad=2)
# group headers and letters
fig.canvas.draw()
def head(ax, t, txt, dx=0.45, dy=0.42):
    p = ax.get_position(); y = p.y1 + dy / fig.get_figheight()
    fig.text(p.x0 - dx / fig.get_figwidth(), y, t, fontsize=9, fontweight="bold", va="bottom")
    if txt: fig.text(p.x0, y, txt, fontsize=7.5, va="bottom")
head(axA, "A", "Error rejection within bins of predicted ΔΔG", dy=0.24); head(axB, "B", None, 0.22, 0.24)
head(axs[0, 0], "C", "Selecting stability-neutral variants", dy=0.24); head(axs[0, 1], "D", "Choosing predicted-stabilizing mutations to test", dy=0.24)
head(axs[1, 0], "E", None, dy=0.10); head(axs[1, 1], "F", None, dy=0.10)
H = [Line2D([], [], c="#333333", ls="-", marker="o", ms=3.4, lw=1.2, label=r"ranked by $\sigma_e$-based probability: P(neutral) in C, E; P($\Delta\Delta G$ < 0) in D, F"),
     Line2D([], [], c=C_BASE, ls="--", marker="o", ms=3.4, mfc="white", lw=1.2, label=r"ranked by $\mu$ alone: smallest |$\mu$| in C, E; lowest $\mu$ in D, F"),
     Line2D([], [], c="#555555", ls=":", lw=1.0, label="all predicted-neutral calls (C, E)"),
     Line2D([], [], c="none", label="shading / error bars: 95% protein-cluster bootstrap CI")]
fig.legend(handles=H, loc="lower center", ncol=2, bbox_to_anchor=(0.53, 0.0), fontsize=6.0, handlelength=2.8, columnspacing=1.6)
save(fig, OUT, "ed_fig4_selective_sweeps"); print(out)
