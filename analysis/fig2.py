"""Fig. 2: predictive accuracy and close-contact epistasis on MegaScale, 180 x 175 mm.
  A, B  predicted vs measured ddG, MegaScale-S / MegaScale-D (8-member ensemble, forward; scatter + KDE contours)
  C     Spearman rho of learned (E_calc) vs measured (E_exp) non-additivity by Calpha-Calpha distance of the two sites,
        95% site-pair bootstrap CIs (B = 2000, default_rng(0))
  D     per-protein Spearman rho of the measured ddG with the double-mutant prediction vs the sum of predicted singles
Reads attribution/epistasis_per_variant.csv (attributions.py). Writes intermediate/epistasis.json (also read by
Extended Data Fig. 1 and numbers.py) and intermediate/epistasis_per_protein.csv."""
import ast
import json

import numpy as np
import pandas as pd

from common import ATTR, INTER, INK, MM, PLUM, GREY, ensemble, letter, save, style, title


def epistasis_numbers():
    d = pd.read_csv(ATTR / "epistasis_per_variant.csv").dropna(subset=["E_exp", "E_pred"])
    d["pair"] = [p + ":" + "-".join(f"{c}{n}" for c, n in sorted((c, n) for c, _, n, _ in ast.literal_eval(m)))
                 for p, m in zip(d.pdb, d.mutation)]
    BINS = ["< 6 Å", "6–9 Å", "> 9 Å"]
    d["bin"] = pd.cut(d.d12, [0, 6, 9, np.inf], right=False, labels=BINS).astype(str)
    rng, B = np.random.default_rng(0), 2000

    def sp(a, b):
        return np.corrcoef(pd.Series(a).rank().values, pd.Series(b).rank().values)[0, 1]

    def boot(g, fn):
        pairs = g.pair.unique()
        idx = {p: np.where(g.pair.values == p)[0] for p in pairs}
        return list(np.nanpercentile([fn(g.iloc[np.concatenate([idx[p] for p in rng.choice(pairs, len(pairs))])])
                                      for _ in range(B)], [2.5, 97.5]))
    rho = lambda g: sp(g.E_exp, g.E_pred)  # noqa: E731
    K = {"n": len(d), "rho_all": rho(d), "bins": {}}
    for b in BINS:
        g = d[d.bin == b]
        K["bins"][b] = dict(n=len(g), n_site_pairs=int(g.pair.nunique()), rho=rho(g), rho_ci=boot(g, rho))
    # partial Spearman controlling for ddG_A + ddG_B (Pearson r of OLS residuals of ranks), same site-pair bootstrap stream
    def partial(g):
        rx, ry, rz = (g[c].rank().values for c in ("E_pred", "E_exp", "add_exp"))
        res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)  # noqa: E731
        return np.corrcoef(res(rx), res(ry))[0, 1]
    for b in BINS:
        g = d[d.bin == b]
        K["bins"][b].update(partial=partial(g), partial_ci=boot(g, partial))
    full, addp = lambda g: sp(g.true_ddg, g.pred_mu), lambda g: sp(g.true_ddg, g.add_pred)  # noqa: E731
    K["rank_full"], K["rank_add_pred"] = full(d), addp(d)
    P = pd.DataFrame([dict(pdb=p.replace(".pdb", ""), n=len(g), full=full(g), addsum=addp(g)) for p, g in d.groupby("pdb")])
    K["per_protein_full_gt_add"], K["n_proteins"] = int((P.full > P.addsum).sum()), len(P)
    P.round(4).to_csv(INTER / "epistasis_per_protein.csv", index=False)
    json.dump(K, open(INTER / "epistasis.json", "w"), indent=1, default=float)


def distance(ax, K):
    bins = list(K["bins"])
    x = np.arange(len(bins))
    ax.axvspan(-0.5, 0.5, color="#F3EAF7", zorder=0, lw=0)
    y = np.array([K["bins"][b]["rho"] for b in bins])
    ci = np.array([K["bins"][b]["rho_ci"] for b in bins])
    ax.vlines(x, ci[:, 0], ci[:, 1], color=PLUM, lw=1.4)
    ax.plot(x, y, "o", color=PLUM, ms=5.5, mec="white", mew=0.8, zorder=3)
    for xi, yi in zip(x, y):
        ax.text(xi + 0.12, yi, f"{yi:.2f}", va="center", fontsize=6.2, color=PLUM)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(x, [f"{b.replace(' Å', '')} Å\n$n$ = {K['bins'][b]['n']:,}" for b in bins])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.1, 0.8)
    ax.grid(True, axis="y")
    ax.set_xlabel(r"$\mathrm{C}\alpha$–$\mathrm{C}\alpha$ distance of the two sites")
    ax.set_ylabel(r"$\rho$, learned vs measured epistasis")
    title(ax, "Learned epistasis is local")


def ranking(ax, K, P):
    from matplotlib.lines import Line2D
    ax.set_box_aspect(1)
    ax.plot([0, 1], [0, 1], ls="--", color=INK, lw=0.8)
    up = (P.full > P.addsum).values
    ax.scatter(P.addsum[up], P.full[up], s=18, color=PLUM, edgecolor="white", lw=0.6, zorder=3)
    ax.scatter(P.addsum[~up], P.full[~up], s=18, color=GREY, edgecolor="white", lw=0.6, zorder=3)
    ax.set_xlim(-0.03, 1)
    ax.set_ylim(-0.03, 1)
    ax.grid(True)
    ax.set_xlabel(r"$\rho$, sum of predicted singles")
    ax.set_ylabel(r"$\rho$, double-mutant prediction")
    ax.text(0.04, 0.96, f"{K['per_protein_full_gt_add']}/{K['n_proteins']} proteins above $y = x$\n"
            f"all doubles: {K['rank_full']:.2f} vs {K['rank_add_pred']:.2f}", transform=ax.transAxes, va="top",
            fontsize=6.2, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#D0D0D0", lw=0.6))
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=PLUM, mec="white", ms=5, label="direct prediction better"),
                       Line2D([], [], marker="o", ls="", color=GREY, mec="white", ms=5, label="additive ≥ direct")],
              fontsize=6, loc="lower right")
    title(ax, "Ranking double mutants per protein")


def main():
    epistasis_numbers()
    style()
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy import stats
    K = json.load(open(INTER / "epistasis.json"))
    P = pd.read_csv(INTER / "epistasis_per_protein.csv")
    t = ensemble("mega_test")
    fig = plt.figure(figsize=(180 * MM, 175 * MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.42, wspace=0.38, left=0.085, right=0.98, top=0.955, bottom=0.075)
    for j, (sub, name, col, cmap) in enumerate([(t[t.num_muts == 1], "MegaScale-S", "#2B5C8F", "Blues"),
                                                (t[t.num_muts >= 2], "MegaScale-D", "#7B4397", "Purples")]):
        ax = fig.add_subplot(gs[0, j])
        x, y = sub.true_ddg.values, sub.mu.values
        ax.scatter(x, y, s=2.0, color=col, alpha=0.18, rasterized=True, zorder=1, lw=0)
        sns.kdeplot(x=x, y=y, ax=ax, cmap=cmap, levels=7, thresh=0.04, alpha=0.75, zorder=2, linewidths=0.8)
        ax.plot([-6, 8], [-6, 8], c="#333333", lw=0.9, ls="--", zorder=3)
        for o in (1, -1):
            ax.plot([-6, 8], [-6 + o, 8 + o], c="#666666", lw=0.6, ls=":", zorder=3)
        ax.set_xlim(-3, 6.5)
        ax.set_ylim(-3, 6.5)
        ax.set_aspect("equal")
        ax.set_xticks(range(-2, 7, 2))
        ax.set_yticks(range(-2, 7, 2))
        r, rho, mae = stats.pearsonr(x, y)[0], stats.spearmanr(x, y)[0], np.abs(x - y).mean()
        ax.text(0.04, 0.96, f"$r = {r:.3f}$\n$\\rho = {rho:.3f}$\nMAE = {mae:.3f}\n$n = {len(x):,}$".replace(",", "{,}"),
                transform=ax.transAxes, va="top", fontsize=6.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#D0D0D0", lw=0.6), zorder=5)
        title(ax, name)
        ax.set_xlabel("Experimental ΔΔG (kcal mol$^{-1}$)")
        ax.set_ylabel("Predicted ΔΔG (kcal mol$^{-1}$)")
        letter(fig, ax, "AB"[j], 0.45)
    ax = fig.add_subplot(gs[1, 0])
    distance(ax, K)
    letter(fig, ax, "C", 0.45)
    ax = fig.add_subplot(gs[1, 1])
    ranking(ax, K, P)
    letter(fig, ax, "D", 0.45)
    save(fig, "Figure_2")


if __name__ == "__main__":
    main()
