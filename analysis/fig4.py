"""Fig. 4: what the uncertainty is good for, from variant to protein to position, 180 x 145 mm.
  A  wrong (non-neutral) selections among the 20% most confident predicted-neutral singles (|mu| < 0.5), ranked by
     |mu| or by P(neutral) under N(mu, (s* sigma_e)^2)
  B  wrong (destabilizing, ddG >= 0.5) picks among the 5 best predicted-stabilizing candidates per protein, ranked by
     mu or by P(ddG < 0); error bars in A-B: 95% protein-cluster bootstrap CIs (B = 1000, default_rng(0))
  C, D  mean sigma_e per protein vs per-protein Pearson r (FireProt-HF, MegaScale-D; proteins with >= 15 variants)
  E  per-protein Spearman rho of per-position sigma_e and MAE (28 MegaScale-S proteins), and 2K5H colored by both
Writes intermediate/selection_sweeps.csv (threshold sweeps with 95% CIs, B = 1000, default_rng(8); read by Extended
Data Fig. 4), intermediate/selection_bootstrap.csv, intermediate/positional_per_protein.csv and positional_2k5h.csv
(read by Extended Data Fig. 5 and numbers.py). The 2K5H renders need PyMOL; without it the renders in assets/ are used."""
import ast
import math
import shutil

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from common import ASSETS, FIREPROT, INTER, MM, REF_DIR, S_SD, S_STAR, ensemble, save, style

SIG, MUT, C_MU = "#2B5C8F", "#D7303A", "#B9BEC4"
cls = lambda y: np.where(y <= -0.5, 0, np.where(y >= 0.5, 2, 1))  # noqa: E731


def selection_sweeps(data):
    """Wrong-selection rates over retention thresholds (A: predicted-neutral calls kept; B: top k per protein)."""
    from scipy.special import ndtr as Phi
    rng, B, rows = np.random.default_rng(8), 1000, []
    for name, d in (("MS-S", data["MS"]), ("FireProt-HF", data["FP"])):
        sd, mu = S_STAR * d.sigma_e.values, d.mu.values
        x = d[cls(mu) == 1].reset_index(drop=True)
        m, sx = x.mu.values, S_STAR * x.sigma_e.values
        margin = 0.5 - np.abs(m) + 1e-9
        P = Phi((0.5 - m) / sx) - Phi((-0.5 - m) / sx) + 1e-9 * margin
        wrong = (cls(x.true_ddg.values) != 1).astype(float)
        prots = x.protein.unique()
        g = {q: np.where(x.protein.values == q)[0] for q in prots}
        boots = [np.concatenate([g[q] for q in rng.choice(prots, len(prots))]) for _ in range(B)]

        def top(score, idx, cov):
            s, w = score[idx], wrong[idx]
            o = np.lexsort((np.arange(len(s)), -s))
            return w[o[:max(1, int(round(cov * len(s))))]].mean()
        for cov in np.round(np.arange(0.10, 0.501, 0.05), 2):
            bsd, obd = {}, {}
            for rn, sc in (("smallest |μ|", margin), ("P(neutral)", P)):
                bs = np.array([top(sc, ix, cov) for ix in boots])
                bsd[rn], obd[rn] = bs, top(sc, np.arange(len(x)), cov)
                rows.append(dict(panel="a", set=name, rule=rn, x=cov, n=len(x), n_units=len(prots), value=obd[rn],
                                 lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), all_called=wrong.mean()))
            dd = bsd["P(neutral)"] - bsd["smallest |μ|"]
            rows.append(dict(panel="a", set=name, rule="difference", x=cov, n=len(x), n_units=len(prots),
                             value=obd["P(neutral)"] - obd["smallest |μ|"], lo=np.percentile(dd, 2.5), hi=np.percentile(dd, 97.5)))
        P0, y = Phi(-mu / sd), d.true_ddg.values
        pidx = pd.factorize(d.protein)[0]
        groups = [np.where(pidx == i)[0] for i in range(pidx.max() + 1)]
        for k in (3, 5, 10, 20, 50):
            keep = [gg for gg in groups if len(gg) >= 2 * k]
            M = np.stack([np.bincount(rng.choice(len(keep), len(keep)), minlength=len(keep)) for _ in range(B)]).astype(float)
            res = {}
            for rn, sc in (("lowest μ", -mu), ("P(ΔΔG < 0)", P0)):
                per = []
                for ix in keep:
                    o = ix[np.lexsort((ix, -sc[ix]))][:k]
                    per.append([(y[o] >= 0.5).mean(), (y[o] <= -0.5).mean()])
                per = np.array(per)
                obs, bt = per.mean(0), (M @ per) / M.sum(1)[:, None]
                res[rn] = (obs, bt)
                for j, met in enumerate(("destab", "stab")):
                    rows.append(dict(panel="b", set=name, rule=rn, metric=met, x=k, n_units=len(keep), value=obs[j],
                                     lo=np.percentile(bt[:, j], 2.5), hi=np.percentile(bt[:, j], 97.5)))
            (o1, b1), (o0, b0) = res["P(ΔΔG < 0)"], res["lowest μ"]
            for j, met in enumerate(("destab", "stab")):
                rows.append(dict(panel="b", set=name, rule="difference", metric=met, x=k, n_units=len(keep), value=o1[j] - o0[j],
                                 lo=np.percentile(b1[:, j] - b0[:, j], 2.5), hi=np.percentile(b1[:, j] - b0[:, j], 97.5)))
    pd.DataFrame(rows).to_csv(INTER / "selection_sweeps.csv", index=False)


def selection_bootstrap(data):
    """Panels A-B at the plotted thresholds: rates for mu only, SD(gamma_s) x 3.33 and sigma_e x s*, with 95% CIs."""
    _erf = np.vectorize(math.erf)
    Phi = lambda z: 0.5 * (1 + _erf(np.asarray(z) / math.sqrt(2)))  # noqa: E731

    def neutral_wrong(d, score, cov=0.2):
        x = d[cls(d.mu.values) == 1]
        w, s = (cls(x.true_ddg.values) != 1).astype(float), score(x)
        return w[np.lexsort((np.arange(len(s)), -s))[:int(round(cov * len(s)))]].mean()

    def top5_destab(d, score, k=5):
        s, y, out = score(d), d.true_ddg.values, []
        for _, ix in d.groupby("protein").indices.items():
            if len(ix) >= 2 * k:
                out.append((y[ix[np.lexsort((ix, -s[ix]))][:k]] >= 0.5).mean())
        return np.mean(out)
    margin = lambda x: 0.5 - np.abs(x.mu.values) + 1e-9  # noqa: E731

    def p_neutral(col, sc):
        return lambda x: (Phi((0.5 - x.mu.values) / (sc * x[col].values)) - Phi((-0.5 - x.mu.values) / (sc * x[col].values))
                          + 1e-9 * margin(x))
    p_stab = lambda col, sc: (lambda x: Phi(-x.mu.values / (sc * x[col].values)))  # noqa: E731
    fns = dict(neutral=[margin, p_neutral("sd", S_SD), p_neutral("sigma_e", S_STAR)],
               stab=[lambda x: -x.mu.values, p_stab("sd", S_SD), p_stab("sigma_e", S_STAR)])
    sets = (("MegaScale-S", data["MS"]), ("FireProt-HF", data["FP"]))
    SELV = {nm: {key: [(neutral_wrong if key == "neutral" else top5_destab)(d, f) for f in fl] for key, fl in fns.items()}
            for nm, d in sets}
    rng, rows = np.random.default_rng(0), []
    for nm, d in sets:
        prots, idx = d.protein.unique(), d.groupby("protein").indices
        for key, fl in fns.items():
            bs = []
            for _ in range(1000):
                parts = []
                for j, p in enumerate(rng.choice(prots, len(prots))):
                    g = d.iloc[idx[p]].copy()
                    g["protein"] = f"{p}#{j}"
                    parts.append(g)
                bd = pd.concat(parts, ignore_index=True)
                bs.append([(neutral_wrong if key == "neutral" else top5_destab)(bd, f) for f in fl])
            bs = np.array(bs) * 100
            lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
            for k, lab in enumerate(["mu_only", "SD_gamma_s", "sigma_e"]):
                rows.append(dict(set=nm, task=key, ranking=lab, pct_wrong=100 * SELV[nm][key][k], ci_lo=lo[k], ci_hi=hi[k]))
            for lab, a in (("sigma_e_minus_SD", 1), ("sigma_e_minus_mu", 0)):
                dlo, dhi = np.percentile(bs[:, 2] - bs[:, a], [2.5, 97.5])
                rows.append(dict(set=nm, task=key, ranking=lab, pct_wrong=100 * (SELV[nm][key][2] - SELV[nm][key][a]),
                                 ci_lo=dlo, ci_hi=dhi))
    pd.DataFrame(rows).round(2).to_csv(INTER / "selection_bootstrap.csv", index=False)


def positional(t):
    """Per protein (MegaScale-S): per-position (site) mean sigma_e and MAE and their correlation across positions."""
    t = t[t.num_muts == 1].copy()
    m = t.mutation.map(lambda s: ast.literal_eval(s)[0])
    t["pos"], t["wt"] = m.map(lambda x: int(x[2])), m.map(lambda x: x[1])
    rows, per = [], {}
    for pdb, g in t.groupby("protein"):
        k = g.groupby(["pos", "wt"]).agg(sigma=("sigma_e", "mean"), mae=("abs_err", "mean")).reset_index()
        per[pdb] = k
        rows.append(dict(pdb=pdb, npos=len(k), pearson=pearsonr(k.sigma, k.mae)[0], spearman=spearmanr(k.sigma, k.mae)[0]))
    pd.DataFrame(rows).sort_values("spearman", ascending=False).to_csv(INTER / "positional_per_protein.csv", index=False)
    k = per["2K5H"].copy()
    k["resi_pdb"] = k.pos + 34
    k.to_csv(INTER / "positional_2k5h.csv", index=False)


def renders():
    """2K5H colored by per-position sigma_e and MAE (min-max scaled 3-residue rolling mean), PyMOL; else assets/."""
    out = INTER / "renders"
    out.mkdir(exist_ok=True)
    try:
        from pymol import cmd
    except ImportError:
        print("PyMOL not installed: using the renders in assets/")
        for f in ("sigma", "mae"):
            shutil.copy(ASSETS / f"fig_positional_render_{f}.png", out)
        return out
    k = pd.read_csv(INTER / "positional_2k5h.csv")
    mm = lambda x: (x - x.min()) / (x.max() - x.min()) * 100  # noqa: E731
    sm = lambda x: x.rolling(3, center=True, min_periods=1).mean()  # noqa: E731
    k["s100"], k["e100"] = mm(sm(k.sigma)), mm(sm(k.mae))
    cmd.load(str(REF_DIR / "pdb_checks" / "2k5h.pdb"), "p")
    cmd.split_states("p")
    cmd.delete("p")
    cmd.set_name("p_0001", "base")
    for o in cmd.get_names("objects"):
        if o != "base":
            cmd.delete(o)
    lo, hi = int(k.resi_pdb.min()), int(k.resi_pdb.max())
    cmd.remove(f"base and not resi {lo}-{hi}")
    cmd.remove("solvent or hydro")
    cmd.hide("everything")
    cmd.show("cartoon")
    for s, v in [("cartoon_fancy_helices", 1), ("cartoon_smooth_loops", 1), ("cartoon_oval_length", 1.3),
                 ("cartoon_oval_width", 0.35), ("cartoon_rect_length", 1.4), ("cartoon_rect_width", 0.45), ("orthoscopic", 1),
                 ("ray_shadows", 0), ("antialias", 2), ("ambient", 0.45), ("direct", 0.55), ("reflect", 0.25),
                 ("ray_opaque_background", 0)]:
        cmd.set(s, v)
    cmd.bg_color("white")
    cmd.orient("base")
    cmd.zoom("base", 2)
    for col, name in (("s100", "sigma"), ("e100", "mae")):
        cmd.alter("base", "b=0")
        for r in k.itertuples():
            cmd.alter(f"base and resi {r.resi_pdb}", f"b={getattr(r, col):.3f}")
        cmd.spectrum("b", "blue_white_red", "base", minimum=0, maximum=100)
        cmd.png(str(out / f"fig_positional_render_{name}.png"), width=2800, height=2400, dpi=600, ray=1)
    return out


def main():
    t = ensemble("mega_test")
    data = {"MS": t[t.num_muts == 1].reset_index(drop=True)}
    fp = ensemble("fireprot_hf")
    data["FP"] = fp[fp.num_muts == 1].reset_index(drop=True)
    selection_sweeps(data)
    selection_bootstrap(data)
    positional(t)
    rdir = renders()
    style("fig4")
    import matplotlib as mpl
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    sel, boot = pd.read_csv(INTER / "selection_sweeps.csv"), pd.read_csv(INTER / "selection_bootstrap.csv")
    pp = pd.read_csv(INTER / "per_protein_N15.csv")
    pos = pd.read_csv(INTER / "positional_per_protein.csv")
    fig = plt.figure(figsize=(180 * MM, 145 * MM))
    outer = fig.add_gridspec(3, 1, height_ratios=[0.8, 0.85, 1.0], hspace=0.62, left=0.08, right=0.955, top=0.955, bottom=0.03)

    def letter(ax, t, dx=0.4):
        fig.canvas.draw()
        p = ax.get_position()
        fig.text(p.x0 - dx / fig.get_figwidth(), p.y1 + 0.10 / fig.get_figheight(), t, fontsize=9, fontweight="bold", va="bottom")
    # ---- row 1: selection
    r1 = outer[0].subgridspec(1, 2, wspace=0.35)
    for j, (panel, metric, x, ttl, sub, l0, l1) in enumerate([
            ("a", None, 0.2, "Selection of predicted neutral variants", "top 20% of predicted-neutral calls", "ranked by |μ|",
             "ranked by P(neutral)"),
            ("b", "destab", 5, "Selection of predicted stabilizing variants", "5 best candidates per protein", "ranked by μ",
             "ranked by P(ΔΔG < 0)")]):
        ax = fig.add_subplot(r1[j])
        d = sel[(sel.panel == panel) & (sel.x == x)]
        if metric:
            d = d[d.metric == metric]
        r0, rs = [r for r in d.rule.unique() if r != "difference"]
        xs, w = np.arange(2), 0.36
        for off, rr, c, lab in [(-w / 2, r0, C_MU, l0), (w / 2, rs, SIG, l1)]:
            v = d[d.rule == rr].set_index("set").loc[["MS-S", "FireProt-HF"]].value.values * 100
            ax.bar(xs + off, v, w, color=c, edgecolor="black", lw=0.4, label=lab, zorder=2)
            bk = boot[(boot.task == ("neutral" if panel == "a" else "stab")) & (boot.ranking == ("mu_only" if c == C_MU else "sigma_e"))
                      ].set_index("set").loc[["MegaScale-S", "FireProt-HF"]]
            assert np.allclose(bk.pct_wrong.values, v, atol=0.06), (bk.pct_wrong.values, v)
            lo, hi = bk.ci_lo.values, bk.ci_hi.values
            ax.errorbar(xs + off, v, yerr=[v - lo, hi - v], fmt="none", ecolor="#333333", elinewidth=0.5, capsize=1.6,
                        capthick=0.5, zorder=3)
            for xi, vi, hii in zip(xs + off, v, hi):
                ax.text(xi, hii + 1.2, f"{vi:.0f}%", ha="center", va="bottom", fontsize=6.2)
        ax.set_xticks(xs, ["MegaScale-S", "FireProt-HF"])
        ax.set_ylim(0, 70)
        ax.set_yticks(range(0, 61, 20))
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
        ax.set_ylabel("Wrong selections (%)")
        ax.set_title(ttl, loc="left", fontsize=7.2, pad=10)
        ax.text(0, 1.01, sub, transform=ax.transAxes, fontsize=6, color="#666666", va="bottom")
        ax.legend(loc="upper left", frameon=False, fontsize=6, handlelength=1.2, labelspacing=0.25)
        letter(ax, "AB"[j], 0.45)
    # ---- row 2: proteins
    r2 = outer[1].subgridspec(1, 2, wspace=0.12)
    ax0 = None
    for j, (sname, lab, col, mk) in enumerate([("FireProt-HF singles", "FireProt-HF", FIREPROT, "^"),
                                               ("MegaScale test doubles", "MegaScale-D", "#7B4397", "s")]):
        ax = fig.add_subplot(r2[j], sharey=ax0)
        ax0 = ax0 or ax
        g = pp[pp.set == sname]
        x, y = g["sigma_intra"].values, g.r.values
        r, p = pearsonr(x, y)
        ax.scatter(x, y, s=14, c=col, marker=mk, edgecolor="white", lw=0.5, zorder=3)
        b = np.polyfit(x, y, 1)
        xx = np.array([x.min(), x.max()])
        ax.plot(xx, np.polyval(b, xx), c=col, lw=1.0, ls="--", zorder=2)
        ptxt = f"p = {p:.3f}" if p >= 0.001 else "p < 0.001"
        ax.text(0.97, 0.96, f"r = {r:.2f}, {ptxt}\n{len(g)} proteins".replace("-", "−"), transform=ax.transAxes,
                ha="right", va="top", fontsize=6.5, color="#333333")
        ax.set_xlim(0.15, 1.0)
        ax.set_ylim(-0.2, 1.0)
        ax.set_xticks(np.arange(0.2, 1.01, 0.2))
        ax.grid(True)
        ax.set_title(lab, loc="left", fontsize=7, pad=3)
        ax.set_xlabel(r"Mean $\sigma_e$ per protein (kcal mol$^{-1}$)")
        if j == 0:
            ax.set_ylabel("Per-protein Pearson r")
        else:
            ax.tick_params(labelleft=False)
        letter(ax, "CD"[j], 0.45 if j == 0 else 0.12)
    # ---- row 3: positions
    mpl.rcParams.update({"axes.labelsize": 7.8, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2})

    def crop(im):
        a = im[..., 3] if im.shape[-1] == 4 else 1 - im[..., :3].min(-1)
        ys, xs_ = np.where(a > 0.02)
        return im[ys.min():ys.max() + 1, xs_.min():xs_.max() + 1]
    gF = outer[2].subgridspec(1, 4, width_ratios=[0.42, 1, 1, 0.05], wspace=0.08)
    axi = fig.add_subplot(gF[0, 0])
    rho, is2k = pos.spearman.values, (pos.pdb == "2K5H").values
    axi.boxplot(rho, positions=[0], widths=0.5, showfliers=False, patch_artist=True,
                boxprops=dict(facecolor="#E3ECF6", edgecolor="#7F9DBF", lw=0.7), medianprops=dict(color=SIG, lw=1.2),
                whiskerprops=dict(color="#7F9DBF", lw=0.7), capprops=dict(color="#7F9DBF", lw=0.7))
    jit = np.random.default_rng(5).uniform(-0.17, 0.17, len(rho))
    axi.scatter(jit[~is2k], rho[~is2k], s=9, color=SIG, lw=0, zorder=3)
    axi.scatter(jit[is2k], rho[is2k], s=18, color=SIG, edgecolor=MUT, lw=1.0, zorder=4)
    axi.annotate("2K5H", (jit[is2k][0], rho[is2k][0]), xytext=(7, 0), textcoords="offset points", fontsize=7, color=MUT, va="center")
    axi.axhline(0, color="#4A4A4A", lw=0.6)
    axi.set_xlim(-0.45, 0.55)
    axi.set_xticks([])
    axi.spines["bottom"].set_visible(False)
    axi.set_ylim(-0.1, 0.9)
    axi.set_ylabel(r"$\rho$, per-position $\sigma_e$ vs MAE")
    axi.set_title(f"all {len(rho)} proteins\nmedian {np.median(rho):.2f}, {(rho > 0).sum()}/{len(rho)} > 0", loc="left",
                  fontsize=7, pad=3)
    letter(axi, "E", 0.45)
    rends = []
    for j, (f, t_) in enumerate([("sigma", r"2K5H colored by $\sigma_e$"), ("mae", "2K5H colored by MAE")]):
        axb = fig.add_subplot(gF[0, j + 1])
        rends.append(axb)
        axb.imshow(crop(mpimg.imread(rdir / f"fig_positional_render_{f}.png")))
        axb.axis("off")
        axb.set_title(t_, fontsize=7.5, pad=2)
    cax = fig.add_subplot(gF[0, 3])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=mpl.colors.LinearSegmentedColormap.from_list("bwr", ["#0000FF", "#FFFFFF", "#FF0000"]))
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["low", "high"])
    cb.ax.tick_params(labelsize=7, length=0)
    cb.outline.set_linewidth(0.5)
    # pack the two renders and the colorbar: each image axes shrunk to its image, 3 mm gaps, centred right of E's box plot
    fig.canvas.draw()
    W = fig.get_figwidth() * 25.4
    for a in rends:
        a.apply_aspect()
        a.set_position(a.get_position(original=False))
    gap, ws, cbw = 3 / W, [a.get_position().width for a in rends], cax.get_position().width
    x_lo, x_hi = axi.get_position().x1 + 14 / W, cax.get_position().x1
    x = x_lo + ((x_hi - x_lo) - (sum(ws) + cbw + 3 * gap)) / 2
    for a, w in zip(rends, ws):
        q = a.get_position()
        a.set_position([x, q.y0, w, q.height])
        x += w + gap
    q = cax.get_position()
    cax.set_position([x + gap * 0.5, q.y0, cbw, q.height])
    save(fig, "Figure_4")


if __name__ == "__main__":
    main()
