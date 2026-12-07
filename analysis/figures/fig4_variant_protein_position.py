"""Fig. 4: what the uncertainty is good for, from variant to protein to position, 180 x 145 mm.
  Row 1, variants: A wrong selections among the 20% most confident predicted-neutral calls (|mu| vs P(neutral)); B wrong
         (destabilizing) picks among the 5 best per protein (mu vs P(ddG < 0)). From figure_selection_numbers.csv, with
         95% protein-cluster bootstrap CIs from fig4_selection_bootstrap.csv (selection_bootstrap.py).
  Row 2, proteins: C-D mean sigma_e per protein against per-protein Pearson r (FireProt-HF, MegaScale-D; >= 15 variants).
  Row 3, positions: E box plot of the per-protein Spearman rho(sigma_e, MAE) across positions for the 28 MegaScale-S
         proteins, and 2K5H colored by per-position sigma_e and MAE (fig_positional_render.py).
Saved at exact size after the text-overlap check (ncs_check.py).
Usage: python fig4_variant_protein_position.py <figure_selection_numbers.csv> <per_protein_N15.csv> <render_dir> <bootstrap.csv> <out_dir>"""
import sys, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.image as mpimg
mpl.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
SEL, PP, P, BOOT, OUT = sys.argv[1:6]
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ncs_check
boot = pd.read_csv(BOOT)
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                     "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "grid.linewidth": 0.4, "grid.alpha": 0.45, "grid.linestyle": ":"})
SIG, ERR, MUT, C_MU, MM = "#2B5C8F", "#7A7A7A", "#D7303A", "#B9BEC4", 1 / 25.4
SETS = [("FireProt-HF singles", "FireProt-HF", "#2A9D8F", "^"),
        ("MegaScale test doubles", "MegaScale-D", "#7B4397", "s")]
sel = pd.read_csv(SEL); pp = pd.read_csv(PP)
from figpaths import DATA
pos = pd.read_csv(DATA + "positional_intra_megascale_v2.csv"); k = pd.read_csv(DATA + "positional_2k5h_intra.csv")

fig = plt.figure(figsize=(180 * MM, 145 * MM))
outer = fig.add_gridspec(3, 1, height_ratios=[0.8, 0.85, 1.0], hspace=0.62, left=0.08, right=0.955, top=0.955, bottom=0.03)
def letter(ax, t, dx=0.4):
    fig.canvas.draw(); p = ax.get_position()
    fig.text(p.x0 - dx / fig.get_figwidth(), p.y1 + 0.10 / fig.get_figheight(), t, fontsize=9, fontweight="bold", va="bottom")
# ---- row 1: selection
r1 = outer[0].subgridspec(1, 2, wspace=0.35)
for j, (panel, metric, x, title, sub, l0, l1) in enumerate([
        ("a", None, 0.2, "Selection of predicted neutral variants", "top 20% of predicted-neutral calls", "ranked by |μ|", "ranked by P(neutral)"),
        ("b", "destab", 5, "Selection of predicted stabilizing variants", "5 best candidates per protein", "ranked by μ", "ranked by P(ΔΔG < 0)")]):
    ax = fig.add_subplot(r1[j]); d = sel[(sel.panel == panel) & (sel.x == x)]
    if metric: d = d[d.metric == metric]
    rules = d.rule.unique(); r0, rs = [r for r in rules if r != "difference"]
    xs = np.arange(2); w = 0.36
    for off, rr, c, lab in [(-w / 2, r0, C_MU, l0), (w / 2, rs, SIG, l1)]:
        g = d[d.rule == rr].set_index("set").loc[["MS-S", "FireProt-HF"]]; v = g.value.values * 100
        ax.bar(xs + off, v, w, color=c, edgecolor="black", lw=0.4, label=lab, zorder=2)
        print(panel, lab, dict(zip(["MS-S", "FireProt-HF"], v.round(1))))
        bk = boot[(boot.task == ("neutral" if panel == "a" else "stab")) & (boot.ranking == ("mu_only" if c == C_MU else "sigma_e"))].set_index("set").loc[["MegaScale-S", "FireProt-HF"]]
        assert np.allclose(bk.pct_wrong.values, v, atol=0.06), (bk.pct_wrong.values, v)
        lo, hi = bk.ci_lo.values, bk.ci_hi.values
        ax.errorbar(xs + off, v, yerr=[v - lo, hi - v], fmt="none", ecolor="#333333", elinewidth=0.5, capsize=1.6, capthick=0.5, zorder=3)
        print("   95% CI", dict(zip(["MS-S", "FireProt-HF"], [f"{a:.1f}-{b:.1f}" for a, b in zip(lo, hi)])))
        for xi, vi, hii in zip(xs + off, v, hi): ax.text(xi, hii + 1.2, f"{vi:.0f}%", ha="center", va="bottom", fontsize=6.2)
    ax.set_xticks(xs, ["MegaScale-S", "FireProt-HF"]); ax.set_ylim(0, 70); ax.set_yticks(range(0, 61, 20)); ax.grid(True, axis="y"); ax.set_axisbelow(True)
    ax.set_ylabel("Wrong selections (%)"); ax.set_title(title, loc="left", fontsize=7.2, pad=10)
    ax.text(0, 1.01, sub, transform=ax.transAxes, fontsize=6, color="#666666", va="bottom")
    ax.legend(loc="upper left", frameon=False, fontsize=6, handlelength=1.2, labelspacing=0.25)
    letter(ax, "AB"[j], 0.45)
# ---- row 2: proteins
r2 = outer[1].subgridspec(1, 2, wspace=0.12); ax0 = None
for j, (sname, lab, col, mk) in enumerate(SETS):
    ax = fig.add_subplot(r2[j], sharey=ax0); ax0 = ax0 or ax; g = pp[pp.set == sname]; x, y = g["sigma_intra"].values, g.r.values
    r, p = pearsonr(x, y); print(sname, round(r, 3), round(p, 4), len(g))
    ax.scatter(x, y, s=14, c=col, marker=mk, edgecolor="white", lw=0.5, zorder=3)
    b = np.polyfit(x, y, 1); xx = np.array([x.min(), x.max()]); ax.plot(xx, np.polyval(b, xx), c=col, lw=1.0, ls="--", zorder=2)
    ptxt = f"p = {p:.3f}" if p >= 0.001 else "p < 0.001"
    ax.text(0.97, 0.96, f"r = {r:.2f}, {ptxt}\n{len(g)} proteins".replace("-", "−"), transform=ax.transAxes,
            ha="right", va="top", fontsize=6.5, color="#333333")
    ax.set_xlim(0.15, 1.0); ax.set_ylim(-0.2, 1.0); ax.set_xticks(np.arange(0.2, 1.01, 0.2)); ax.grid(True)
    ax.set_title(lab, loc="left", fontsize=7, pad=3); ax.set_xlabel(r"Mean $\sigma_e$ per protein (kcal mol$^{-1}$)")
    if j == 0: ax.set_ylabel("Per-protein Pearson r")
    else: ax.tick_params(labelleft=False)
    letter(ax, "CD"[j], 0.45 if j == 0 else 0.12)
# ---- row 3: positions
mpl.rcParams.update({"axes.labelsize": 7.8, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2})
def crop(im):
    a = im[..., 3] if im.shape[-1] == 4 else 1 - im[..., :3].min(-1)
    ys, xs_ = np.where(a > 0.02); return im[ys.min():ys.max() + 1, xs_.min():xs_.max() + 1]
gF = outer[2].subgridspec(1, 4, width_ratios=[0.42, 1, 1, 0.05], wspace=0.08)
axi = fig.add_subplot(gF[0, 0]); rho = pos.spearman.values; is2k = (pos.pdb == "2K5H").values
axi.boxplot(rho, positions=[0], widths=0.5, showfliers=False, patch_artist=True,
            boxprops=dict(facecolor="#E3ECF6", edgecolor="#7F9DBF", lw=0.7), medianprops=dict(color=SIG, lw=1.2),
            whiskerprops=dict(color="#7F9DBF", lw=0.7), capprops=dict(color="#7F9DBF", lw=0.7))
jit = np.random.default_rng(5).uniform(-0.17, 0.17, len(rho))
axi.scatter(jit[~is2k], rho[~is2k], s=9, color=SIG, lw=0, zorder=3); axi.scatter(jit[is2k], rho[is2k], s=18, color=SIG, edgecolor=MUT, lw=1.0, zorder=4)
axi.annotate("2K5H", (jit[is2k][0], rho[is2k][0]), xytext=(7, 0), textcoords="offset points", fontsize=7, color=MUT, va="center")
axi.axhline(0, color="#4A4A4A", lw=0.6); axi.set_xlim(-0.45, 0.55); axi.set_xticks([]); axi.spines["bottom"].set_visible(False); axi.set_ylim(-0.1, 0.9)
axi.set_ylabel(r"$\rho$, per-position $\sigma_e$ vs MAE")
axi.set_title(f"all {len(rho)} proteins\nmedian {np.median(rho):.2f}, {(rho > 0).sum()}/{len(rho)} > 0", loc="left", fontsize=7, pad=3)
letter(axi, "E", 0.45)
renders = []
for j, (f, t) in enumerate([("sigma", r"2K5H colored by $\sigma_e$"), ("mae", "2K5H colored by MAE")]):
    axb = fig.add_subplot(gF[0, j + 1]); renders.append(axb); axb.imshow(crop(mpimg.imread(f"{P}/fig_positional_render_{f}.png"))); axb.axis("off"); axb.set_title(t, fontsize=7.5, pad=2)
cax = fig.add_subplot(gF[0, 3])
cb = mpl.colorbar.ColorbarBase(cax, cmap=mpl.colors.LinearSegmentedColormap.from_list("bwr", ["#0000FF", "#FFFFFF", "#FF0000"]))
cb.set_ticks([0, 1]); cb.set_ticklabels(["low", "high"]); cb.ax.tick_params(labelsize=7, length=0); cb.outline.set_linewidth(0.5)
# pack the two renders and the colorbar: shrink each image axes to its drawn image, 3 mm gaps, centered in the space right of E's box plot
fig.canvas.draw(); W = fig.get_figwidth() * 25.4
for a in renders: a.apply_aspect(); a.set_position(a.get_position(original=False))
gap = 3 / W; ws = [a.get_position().width for a in renders]; cbw = cax.get_position().width
x_lo = axi.get_position().x1 + 14 / W; x_hi = cax.get_position().x1
x = x_lo + ((x_hi - x_lo) - (sum(ws) + cbw + 3 * gap)) / 2
for a, w in zip(renders, ws):
    q = a.get_position(); a.set_position([x, q.y0, w, q.height]); x += w + gap
q = cax.get_position(); cax.set_position([x + gap * 0.5, q.y0, cbw, q.height])
print("2K5H rho", round(float(rho[is2k][0]), 3))
ncs_check.save_exact(fig, f"{OUT}/fig4_variant_protein_position", "fig4_variant_protein_position")
print("ok", round(np.median(rho), 3), int((rho > 0).sum()), round(rho.mean(), 3))
