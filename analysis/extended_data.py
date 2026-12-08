"""Extended Data Figs. 1-6, one function each. Inputs: the attribution outputs (attributions.py), the intermediate tables of
Figs. 2-4 (fig2.py epistasis.json, fig4.py selection_sweeps.csv / positional_2k5h.csv) and tables.py (ablation_table.csv).
ED4 also writes intermediate/per_bin.csv (within-bin selective prediction with its protein-cluster bootstrap CI)."""
import ast
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde, pearsonr, spearmanr
from common import (ATTR, INTER, MM, UNIT, S_STAR, S_SD, SIG, INK, PLUM, SIGMA, FIREPROT, ensemble, ddg_bins,
                    keep_mask, coverage_curves, rmse_rmv, style, letter, title, save)


# ---------------------------------------------------------------------------------------------- ED1 additivity
def ed1():
    """A experimental additivity of MegaScale test doubles (ddG_AB vs ddG_A + ddG_B, measured); B E_calc vs E_exp."""
    K = json.load(open(INTER / "epistasis.json"))
    d = pd.read_csv(ATTR / "epistasis_per_variant.csv").dropna(subset=["E_exp", "E_pred"])

    def density(ax, x, y, lx, ly, col, light):
        ax.scatter(x, y, s=1.6, color=col, alpha=0.12, lw=0, rasterized=True, zorder=1)
        xx, yy = np.mgrid[lx[0]:lx[1]:200j, ly[0]:ly[1]:200j]
        zz = gaussian_kde(np.vstack([x, y]), bw_method=0.2)(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
        lv = np.quantile(zz[zz > zz.max() * 0.03], [0.25, 0.55, 0.8, 0.94])
        ax.contour(xx, yy, zz, levels=lv, colors="white", linewidths=1.4, alpha=0.95, zorder=2)
        ax.contour(xx, yy, zz, levels=lv, cmap=mpl.colors.LinearSegmentedColormap.from_list("c", [light, col]), linewidths=0.7, zorder=3)
        ax.set_xlim(*lx); ax.set_ylim(*ly); ax.set_box_aspect(1); ax.grid(True)

    def box(ax, lines):
        ax.text(0.04, 0.96, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=6.3,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#D0D0D0", lw=0.6), zorder=5)
    fig, axs = plt.subplots(1, 2, figsize=(180 * MM, 88 * MM), gridspec_kw=dict(wspace=0.38, left=0.09, right=0.97, top=0.90, bottom=0.14))
    ax = axs[0]; density(ax, d.add_exp.values, d.true_ddg.values, (-2.5, 9.0), (-2.5, 7.0), "#4A5568", "#D5DAE1")
    rho_add = spearmanr(d.true_ddg, d.add_exp)[0]
    ax.plot([-2.5, 7.0], [-2.5, 7.0], ls="--", color=INK, lw=0.8, zorder=4); box(ax, [f"$\\rho = {rho_add:.2f}$"])
    ax.set_xlabel(r"$\Delta\Delta G_{A} + \Delta\Delta G_{B}$, measured (" + UNIT + ")")
    ax.set_ylabel(r"$\Delta\Delta G_{AB}$, measured (" + UNIT + ")")
    title(ax, "Experimental additivity"); letter(fig, ax, "A", 0.45)
    ax = axs[1]; density(ax, d.E_exp.values, d.E_pred.values, (-5.0, 2.5), (-4.0, 2.5), PLUM, "#E4D2EE")
    ax.axhline(0, color="#8A8F96", lw=0.5); ax.axvline(0, color="#8A8F96", lw=0.5)
    ax.plot([-4, 2.5], [-4, 2.5], ls="--", color=INK, lw=0.8, zorder=4)
    box(ax, [f"$\\rho = {K['rho_all']:.2f}$", f"$n = {K['n']:,}$".replace(",", "{,}")])
    ax.set_xlabel(r"$E_\mathrm{exp}$ (" + UNIT + ")"); ax.set_ylabel(r"$E_\mathrm{calc}$ (" + UNIT + ")")
    title(ax, "Learned non-additivity"); letter(fig, ax, "B", 0.45)
    save(fig, "Extended_Data_Figure_1")


# ---------------------------------------------------------------------------------------------- ED2 ablations
def ed2():
    """Change in Pearson r vs the full model per benchmark (mean over seeds 42-45; tables.py ablation_table.csv).
    Error bars: +-1 seed SD of the full model on that set; open markers = change smaller than that SD."""
    SETS = ["MegaScale-S", "MegaScale-D", "FireProt-HF", "PTMUL-D"]
    t = pd.read_csv(INTER / "ablation_table.csv").set_index(["label", "set"])
    FULL = {s: (round(t.loc[("Full model", s), "mean_r"], 3), round(t.loc[("Full model", s), "sd_r"], 3)) for s in SETS}
    ABL = {n: [round(t.loc[(n, s), "mean_r"], 3) for s in SETS]
           for n in ["No MadraX features", "Singles only", "MadraX features only", "No physics module", "No epistasis module"]}
    COL = {"MegaScale-S": SIG, "MegaScale-D": PLUM, "FireProt-HF": FIREPROT, "PTMUL-D": "#C0762B"}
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
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.005), bbox_transform=fig.transFigure, ncol=2, fontsize=6,
              handletextpad=0.2, columnspacing=1.0, title="error bars: ±1 seed SD of the full model", title_fontsize=5.8)
    save(fig, "Extended_Data_Figure_2")


# ---------------------------------------------------------------------------------------------- ED3 sigma_e vs SD(gamma_s)
def ed3():
    """sigma_e vs the plain 8-seed spread SD(gamma_s), singles (top) and doubles (bottom), MegaScale test.
    A calibration (raw sigma_e, x s*, SD x 3.33; ENCE); B MAE of kept predictions removing by either score, globally or within
    bins of predicted ddG, with random and oracle; C Pearson r of the kept predictions."""
    COL = {"singles": ("#2B5C8F", "#8DB4DC"), "doubles": ("#7B4397", "#C9A6DA")}; SDC, RAND, ORC = "#E07B39", "#7F8C8D", "#555555"
    t = ensemble("mega_test")
    fig, axs = plt.subplots(2, 3, figsize=(180 * MM, 122 * MM),
                            gridspec_kw=dict(hspace=0.45, wspace=0.42, left=0.09, right=0.985, top=0.9, bottom=0.17))
    for r, (setn, mk, d) in enumerate([("singles", "o", t[t.num_muts == 1]), ("doubles", "s", t[t.num_muts == 2])]):
        deep, light = COL[setn]; lab = setn.capitalize(); err = (d.true_ddg - d.mu).values
        ax = axs[r, 0]; ax.plot([0, 2], [0, 2], ls="--", c=INK, lw=0.8); ax.text(1.62, 1.86, "$y = x$", fontsize=6, ha="right")
        for u, c, ls, m_, name in [(d.sigma_e.values, light, ":", mk, r"raw $\sigma_e$"),
                                   (S_STAR * d.sigma_e.values, deep, "-", mk, r"$\sigma_e$ × 1.71"),
                                   (S_SD * d.sd.values, SDC, "-", "D", r"SD($\gamma_s$) × 3.33")]:
            rmv, rmse, e = rmse_rmv(u, err)
            ax.plot(rmv, rmse, ls=ls, marker=m_, c=c, ms=2.6, lw=1.1, label=f"{name}, ENCE {e:.2f}")
        ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.set_aspect("equal"); ax.grid(True); ax.set_ylabel(f"RMSE ({UNIT})")
        ax.set_title(lab, loc="left", fontsize=7, pad=3)
        ax.legend(loc="lower right", bbox_to_anchor=(1.07, -0.03), fontsize=5.5, handlelength=1.0, labelspacing=0.2, handletextpad=0.4)
        if r == 1: ax.set_xlabel(f"Predicted uncertainty, RMV ({UNIT})")
        c = coverage_curves(d, cols=(("sigma", "sigma_e"), ("sd", "sd")))
        get = lambda rule: c[c.rule == rule].sort_values("coverage")  # noqa: E731
        STY = [("sigma_global", dict(ls="-", c=deep, lw=1.4, marker=mk, ms=2.8, markevery=3)),
               ("sigma_within_bin", dict(ls="--", c=deep, lw=1.2, marker=mk, ms=3, markevery=3, mfc="white", mew=0.9)),
               ("sd_global", dict(ls="-", c=SDC, lw=1.2, marker="D", ms=2.4, markevery=3)),
               ("sd_within_bin", dict(ls="--", c=SDC, lw=1.1, marker="D", ms=2.6, markevery=3, mfc="white", mew=0.9))]
        ax = axs[r, 1]
        for rule, kw in [("oracle", dict(ls=":", c=ORC, lw=1.1)), ("random", dict(ls="--", c=RAND, lw=0.8))] + STY:
            g = get(rule); ax.plot(g.coverage * 100, g.mae, **kw)
        ax.set_xlim(100, 10); ax.set_ylim(0, None); ax.grid(True); ax.set_ylabel(f"MAE of kept predictions ({UNIT})")
        ax.set_title(lab, loc="left", fontsize=7, pad=3)
        ax = axs[r, 2]
        for rule, kw in STY:
            g = get(rule); ax.plot(g.coverage * 100, g.pearson, **kw)
        ax.axhline(get("sigma_global").pearson.iloc[-1], c=RAND, lw=0.8, ls="--")
        ax.set_xlim(100, 10); ax.set_ylim(0, 1); ax.grid(True); ax.set_ylabel("Pearson r of kept predictions")
        ax.set_title(lab, loc="left", fontsize=7, pad=3)
        if r == 1:
            for j in (1, 2): axs[r, j].set_xlabel("Predictions kept (%)")
    for j, ttl in enumerate(["Error-based calibration", "Error rejection", "Ranking of the kept set"]):
        ax = axs[0, j]; ax.text(-0.3 if j else -0.42, 1.2, "ABC"[j], transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
        ax.text(-0.05 if j else -0.2, 1.2, ttl, transform=ax.transAxes, fontsize=7.5, va="bottom")
    H = [Line2D([], [], c="#2B5C8F", ls="-", lw=1.4, label=r"remove by $\sigma_e$ (evidential)"),
         Line2D([], [], c=SDC, ls="-", lw=1.4, label=r"remove by SD($\gamma_s$) (8-seed spread)"),
         Line2D([], [], c="#333333", ls="-", lw=1.2, label="whole set"),
         Line2D([], [], c="#333333", ls="--", marker="o", ms=3, mfc="white", lw=1.1, label="within bins of predicted ΔΔG"),
         Line2D([], [], c=RAND, ls="--", lw=0.8, label="random (B) / all predictions (C)"),
         Line2D([], [], c=ORC, ls=":", lw=1.1, label="oracle (B)")]
    fig.legend(handles=H, loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.0), fontsize=6, handlelength=2.6, columnspacing=1.4)
    save(fig, "Extended_Data_Figure_3")


# ---------------------------------------------------------------------------------------------- ED4 selective prediction
def per_bin(nboot=1000):
    """Within each bin of predicted ddG: MAE reduction when the 50% highest-sigma_e predictions of the bin are removed,
    with a 95% protein-cluster bootstrap CI (default_rng(0), one stream: singles, then doubles; bins with < 10 variants in
    a resample are skipped), and the share of the bin kept by the global 50% sigma_e filter. Writes intermediate/per_bin.csv."""
    t = ensemble("mega_test")
    rng = np.random.default_rng(0)
    rows = []
    for name, d in [("singles", t[t.num_muts == 1]), ("doubles", t[t.num_muts >= 2])]:
        d = d.reset_index(drop=True)
        b, labels = ddg_bins(d.mu.values)
        d = d.assign(bin=b)
        prots = d.pdb.unique(); idx_by = {p: np.where(d.pdb.values == p)[0] for p in prots}
        boot = {i: [] for i in range(len(labels))}
        for _ in range(nboot):
            s = d.iloc[np.concatenate([idx_by[p] for p in rng.choice(prots, len(prots))])].reset_index(drop=True)
            for i in range(len(labels)):
                g = s[s.bin.values == i]
                if len(g) < 10: continue
                e = g.abs_err.values
                boot[i].append(1 - e[keep_mask(g.sigma_e.values, 0.5)].mean() / e.mean())
        glob50 = keep_mask(d.sigma_e.values, 0.5)
        for i, lab in enumerate(labels):
            s = d[d.bin == i]; e = s.abs_err.values; x = np.asarray(boot[i], float); x = x[np.isfinite(x)]
            rows.append(dict(set=name, bin=lab, n=len(s), n_proteins=s.pdb.nunique(), mae_full=e.mean(),
                             reldrop50_sigma=1 - e[keep_mask(s.sigma_e.values, 0.5)].mean() / e.mean(),
                             ci_lo=float(np.percentile(x, 2.5)), ci_hi=float(np.percentile(x, 97.5)),
                             retained_by_global_sigma50=glob50[d.bin.values == i].mean()))
    pd.DataFrame(rows).to_csv(INTER / "per_bin.csv", index=False)


def ed4():
    """A-B per-bin MAE reduction at 50% kept (per_bin.csv); C-F selection sweeps (fig4.py selection_sweeps.csv)."""
    pb = pd.read_csv(INTER / "per_bin.csv"); r = pd.read_csv(INTER / "selection_sweeps.csv")
    NAMES = {"<=-0.5": "≤ −0.5", "-0.5..0.5": "−0.5 to 0.5", "0.5..1.5": "0.5 to 1.5", "1.5..3": "1.5 to 3", ">3": "> 3"}
    COL = {"MS-S": SIG, "FireProt-HF": FIREPROT}; MK = {"MS-S": "o", "FireProt-HF": "^"}
    LAB = {"MS-S": "MegaScale-S", "FireProt-HF": "FireProt-HF"}; C_BASE = "#7F8C8D"
    fig = plt.figure(figsize=(180 * MM, 178 * MM))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 2.05], hspace=0.48, left=0.085, right=0.98, top=0.94, bottom=0.10)
    top = outer[0].subgridspec(1, 2, wspace=0.08); bot = outer[1].subgridspec(2, 2, hspace=0.52, wspace=0.30)
    axA = fig.add_subplot(top[0]); axB = fig.add_subplot(top[1], sharey=axA)
    for ax, (setn, lab, col) in zip([axA, axB], [("singles", "Single mutants (MegaScale-S)", SIG), ("doubles", "Double mutants (MegaScale-D)", PLUM)]):
        p = pb[pb.set == setn].reset_index(drop=True); x = np.arange(len(p))
        v = p.reldrop50_sigma.values * 100; ci = p[["ci_lo", "ci_hi"]].values * 100
        ax.bar(x, v, 0.58, color=col, edgecolor="black", lw=0.4, zorder=2)
        ax.errorbar(x, v, yerr=[v - ci[:, 0], ci[:, 1] - v], fmt="none", ecolor="black", elinewidth=0.6, capsize=1.6, zorder=3)
        for xi, vi, hi in zip(x, v, ci[:, 1]):
            ax.text(xi, max(hi, 0) + 1.2, f"{vi:.0f}%".replace("-", "−"), ha="center", va="bottom", fontsize=6.2)
        ax.axhline(0, c="black", lw=0.6); ax.grid(True, axis="y"); ax.set_axisbelow(True)
        ax.set_xticks(x, [NAMES.get(b, b) + f"\n$n$ = {n:,}" for b, n in zip(p.bin, p.n)], fontsize=6.2)
        ax.set_xlabel(f"Bin of predicted ΔΔG ({UNIT})"); title(ax, lab)
    axA.set_ylabel("MAE reduction at 50% kept (%)"); axA.set_ylim(-25, 50); axB.tick_params(labelleft=False)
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
    fig.canvas.draw()

    def head(ax, t, txt, dx=0.45, dy=0.42):
        p = ax.get_position(); y = p.y1 + dy / fig.get_figheight()
        fig.text(p.x0 - dx / fig.get_figwidth(), y, t, fontsize=9, fontweight="bold", va="bottom")
        if txt: fig.text(p.x0, y, txt, fontsize=7.5, va="bottom")
    head(axA, "A", "Error rejection within bins of predicted ΔΔG", dy=0.24); head(axB, "B", None, 0.22, 0.24)
    head(axs[0, 0], "C", "Selecting stability-neutral variants", dy=0.24)
    head(axs[0, 1], "D", "Choosing predicted-stabilizing mutations to test", dy=0.24)
    head(axs[1, 0], "E", None, dy=0.10); head(axs[1, 1], "F", None, dy=0.10)
    H = [Line2D([], [], c="#333333", ls="-", marker="o", ms=3.4, lw=1.2, label=r"ranked by $\sigma_e$-based probability: P(neutral) in C, E; P($\Delta\Delta G$ < 0) in D, F"),
         Line2D([], [], c=C_BASE, ls="--", marker="o", ms=3.4, mfc="white", lw=1.2, label=r"ranked by $\mu$ alone: smallest |$\mu$| in C, E; lowest $\mu$ in D, F"),
         Line2D([], [], c="#555555", ls=":", lw=1.0, label="all predicted-neutral calls (C, E)"),
         Line2D([], [], c="none", label="shading / error bars: 95% protein-cluster bootstrap CI")]
    fig.legend(handles=H, loc="lower center", ncol=2, bbox_to_anchor=(0.53, 0.0), fontsize=6.0, handlelength=2.8, columnspacing=1.6)
    save(fig, "Extended_Data_Figure_4")


# ---------------------------------------------------------------------------------------------- ED5 protein / position
def ed5():
    """A mean sigma_e per protein vs per-protein Pearson r (>= 15 test singles); B per-protein Spearman rho of per-position
    MAE against sigma_e, site baseline g0 and substitution part g - g0; C 2K5H per-position sigma_e and MAE.
    Writes intermediate/ed5_numbers.json."""
    pp = pd.read_csv(INTER / "per_protein_N15.csv"); pp = pp[pp.set == "MegaScale test singles"]
    g0 = pd.read_csv(INTER / "positional_g0_vs_mae.csv"); k = pd.read_csv(INTER / "positional_2k5h.csv")
    ERR = "#7A7A7A"
    fig = plt.figure(figsize=(180 * MM, 128 * MM))
    gs0 = fig.add_gridspec(2, 1, height_ratios=[1.45, 1.02], hspace=0.42, left=0.085, right=0.975, top=0.93, bottom=0.085)
    r1 = gs0[0].subgridspec(1, 2, width_ratios=[1.25, 1], wspace=0.32); out = {}
    ax = fig.add_subplot(r1[0]); x, y = pp.sigma_intra.values, pp.r.values; r, p = pearsonr(x, y)
    ax.scatter(x, y, s=14, c=SIG, marker="o", edgecolor="white", lw=0.5, zorder=3)
    b = np.polyfit(x, y, 1); xx = np.array([x.min(), x.max()]); ax.plot(xx, np.polyval(b, xx), c=SIG, lw=1.0, ls="--", zorder=2)
    ax.text(0.97, 0.96, f"r = {r:.2f}, p = {p:.3f}\n{len(pp)} proteins".replace("-", "−"), transform=ax.transAxes, ha="right",
            va="top", fontsize=6.5, color="#333333")
    ax.set_ylim(-0.2, 1.0); ax.grid(True); ax.set_xlabel(r"Mean $\sigma_e$ per protein (" + UNIT + ")"); ax.set_ylabel("Per-protein Pearson r")
    title(ax, "MegaScale-S: protein flagging"); letter(fig, ax, "A", 0.45); out["A"] = dict(r=round(r, 3), p=round(p, 4), n=len(pp))
    ax = fig.add_subplot(r1[1])
    cols = [("rho_sigma", "σ$_e$", SIG), ("rho_g0", "site\ng$_0$", "#8C8C8C"), ("rho_gm", "subst.\ng − g$_0$", SIGMA)]
    for i, (c, lab, colr) in enumerate(cols):
        v = g0[c].values
        ax.boxplot(v, positions=[i], widths=0.55, showfliers=False, patch_artist=True, boxprops=dict(facecolor="white", edgecolor=colr, lw=0.8),
                   medianprops=dict(color=colr, lw=1.3), whiskerprops=dict(color=colr, lw=0.7), capprops=dict(color=colr, lw=0.7))
        ax.scatter(i + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, s=6, color=colr, lw=0, alpha=0.8, zorder=3)
        ax.text(i, 1.12, f"median {np.median(v) + 0:.2f}".replace("-0.00", "0.00").replace("-", "−") + f"\n{(v > 0).sum()}/{len(v)} > 0",
                ha="center", va="top", fontsize=5.8)
        out.setdefault("B", {})[c] = [round(float(np.median(v)), 3), int((v > 0).sum())]
    ax.axhline(0, c="k", lw=0.5); ax.set_xticks(range(3), [c[1] for c in cols], fontsize=6.4); ax.set_ylim(-0.6, 1.15)
    ax.set_yticks(np.arange(-0.5, 1.01, 0.5))
    ax.set_ylabel("ρ per protein, per-position\nuncertainty vs MAE"); title(ax, f"Positional link, {len(g0)} MegaScale-S proteins")
    letter(fig, ax, "B", 0.6)
    axC = fig.add_subplot(gs0[1])
    mm = lambda x: (x - x.min()) / (x.max() - x.min()); sm = lambda x: x.rolling(3, center=True, min_periods=1).mean()  # noqa: E731
    ys, ye = mm(sm(k.sigma)), mm(sm(k.mae))
    axC.fill_between(k.pos, ys, ye, color="#E3ECF6", lw=0, zorder=0)
    axC.plot(k.pos, ys, "-o", c=SIG, ms=2.4, lw=1.2, label=r"uncertainty $\sigma_e$")
    axC.plot(k.pos, ye, "-s", c=ERR, ms=2.2, lw=1.1, label="prediction error (MAE)")
    rC, rhoC = pearsonr(k.sigma, k.mae)[0], spearmanr(k.sigma, k.mae)[0]; out["C"] = dict(n_pos=len(k), r=round(rC, 3), rho=round(rhoC, 3))
    axC.set_xlim(k.pos.min() - 0.5, k.pos.max() + 0.5); axC.set_ylim(-0.03, 1.12); axC.set_yticks([0, 0.5, 1])
    axC.set_xticks([1, 10, 20, 30, 40, 50, 62])
    axC.set_xlabel("Sequence position (2K5H)"); axC.set_ylabel("Relative value\n(per position, 0–1)")
    axC.legend(loc="upper left", ncol=2, frameon=False, bbox_to_anchor=(0.0, 1.06), handlelength=1.6)
    axC.text(1.0, 1.04, f"Pearson r = {rC:.2f}, Spearman ρ = {rhoC:.2f} (unsmoothed)", transform=axC.transAxes, ha="right", va="top", fontsize=6.5)
    title(axC, "2K5H along the sequence (62 positions)", pad=12); letter(fig, axC, "C", 0.45, 0.12)
    save(fig, "Extended_Data_Figure_5")
    json.dump(out, open(INTER / "ed5_numbers.json", "w"), indent=1, default=str)


# ---------------------------------------------------------------------------------------------- ED6 packing, locality
def ed6():
    """A share of the variance of the mu attributions per feature, singles vs doubles, with the 95% protein-bootstrap CI of
    the doubles volume share (variance_shares.csv); B environment attribution per node by distance shell from the mutated
    site, with the site / > 9 A ratio and its CI (numbers.json, environment locality)."""
    vs = pd.read_csv(ATTR / "variance_shares.csv").set_index(["subset", "feature"])
    pa = json.load(open(ATTR / "numbers.json"))["environment locality"]
    fig = plt.figure(figsize=(180 * MM, 72 * MM))
    r3 = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.45, left=0.13, right=0.975, top=0.88, bottom=0.17)
    axC = fig.add_subplot(r3[0]); F = ["Volume", "Hydrophobicity", "VdW Clashes", "Polar Solvation", "Cyclic", "Aromatic", "VdW Energy"]
    lab = {"VdW Clashes": "Clashes", "Polar Solvation": "Polar solvation", "VdW Energy": "VdW energy"}
    m = vs.var_share; yy = np.arange(len(F)); h = 0.38
    axC.barh(yy - h / 2, [m["singles", f] * 100 for f in F], h, color="#8DB4DC", label="singles")
    axC.barh(yy + h / 2, [m["doubles", f] * 100 for f in F], h, color=PLUM, label="doubles")
    pv, cl, chh = (vs.loc[("doubles", "Volume"), c] * 100 for c in ("share", "ci_lo", "ci_hi"))
    axC.errorbar([pv], [0 + h / 2], xerr=[[pv - cl], [chh - pv]], fmt="none", ecolor="k", elinewidth=0.6, capsize=1.5)
    axC.set_yticks(yy, [lab.get(f, f) for f in F]); axC.set_ylim(len(F) - 0.5, -0.6); axC.set_xlim(0, 62); axC.grid(True, axis="x")
    axC.set_xlabel("share of variance of μ attributions (%)")
    axC.legend(loc="lower right", fontsize=6.2, title="error bar: 95% CI (doubles volume)", title_fontsize=5.6)
    title(axC, "Doubles shift towards packing"); letter(fig, axC, "A", 0.75)
    axD = fig.add_subplot(r3[1]); sh = pa["env_per_node_share"]; xs = np.arange(4)
    axD.bar(xs, np.array(sh) * 100, 0.62, color=["#2B5C8F", "#6E95BF", "#A9C2DE", "#D6E2EF"], edgecolor="#2B5C8F", lw=0.5)
    for x_, v in zip(xs, sh): axD.text(x_, v * 100 + 0.4, f"{v * 100:.1f}", ha="center", va="bottom", fontsize=6.2)
    axD.set_xticks(xs, ["mutated\nsite", "0–6 Å", "6–9 Å", "> 9 Å"]); axD.set_ylim(0, 31); axD.grid(True, axis="y")
    axD.set_ylabel("environment attribution\nper node (%)")
    axD.text(0.98, 0.95, f"site vs > 9 Å:\n{pa['env_site_over_periphery']:.1f}× [{pa['ci'][0]:.1f}, {pa['ci'][1]:.1f}]",
             transform=axD.transAxes, ha="right", va="top", fontsize=6.2)
    title(axD, "Attribution is local"); letter(fig, axD, "B", 0.6)
    save(fig, "Extended_Data_Figure_6")


def main(which=None):
    if not which or 4 in which: per_bin()
    for k, f in enumerate([ed1, ed2, ed3, ed4, ed5, ed6], 1):
        if which and k not in which: continue
        style("base"); f(); plt.close("all")


if __name__ == "__main__":
    import sys
    main([int(a) for a in sys.argv[1:]] or None)
