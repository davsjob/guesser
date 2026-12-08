"""Fig. 3: calibration and error rejection on the MegaScale test set, one row (A-C), 180 x 68 mm.
Singles (blue) and doubles (purple), 8-member ensemble, forward.
  A  error-based calibration over deciles of sigma_e: raw (dotted) and x s* = 1.708 (solid; ENCE in the legend)
  B  MAE of kept predictions when removing by sigma_e over the whole set (solid) or within bins of predicted ddG (dashed)
  C  Pearson r of the kept predictions
Writes intermediate/coverage_curves.csv (also read by Extended Data Fig. 3 and numbers.py)."""
import numpy as np
import pandas as pd

from common import INK, INTER, MM, S_STAR, UNIT, coverage_curves, ensemble, letter, rmse_rmv, save, style, title

COL = {"singles": ("#2B5C8F", "#8DB4DC"), "doubles": ("#7B4397", "#C9A6DA")}
RAND, ORC = "#7F8C8D", "#555555"


def main():
    t = ensemble("mega_test")
    sets = {"singles": t[t.num_muts == 1], "doubles": t[t.num_muts == 2]}
    cc = pd.concat([coverage_curves(d).assign(set=n) for n, d in sets.items()])
    cc.to_csv(INTER / "coverage_curves.csv", index=False)
    style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(180 * MM, 68 * MM))
    outer = fig.add_gridspec(1, 1, left=0.075, right=0.975, top=0.90, bottom=0.28)
    r1 = outer[0].subgridspec(1, 3, wspace=0.42, width_ratios=[1, 1.1, 1.1])
    axA, axB, axC = [fig.add_subplot(r1[j]) for j in range(3)]
    axA.plot([0, 2], [0, 2], ls="--", c=INK, lw=0.8)
    axA.text(1.62, 1.84, "$y = x$", fontsize=6, color=INK, ha="right")
    for setn, mk in (("singles", "o"), ("doubles", "s")):
        d = sets[setn]
        deep, light = COL[setn]
        err = (d.true_ddg - d.mu).values
        for u, c, ls, lw, ms, name in [(d.sigma_e.values, light, ":", 0.9, 2.2, r"raw $\sigma_e$"),
                                       (S_STAR * d.sigma_e.values, deep, "-", 1.2, 2.8, r"$\sigma_e$ × 1.71")]:
            rmv, rmse, e = rmse_rmv(u, err)
            axA.plot(rmv, rmse, ls=ls, marker=mk, c=c, ms=ms, lw=lw, label=f"{setn.capitalize()}, {name}: ENCE {e:.2f}",
                     zorder=3 if ls == "-" else 2)
        c_ = cc[cc.set == setn]
        get = lambda rule: c_[c_.rule == rule].sort_values("coverage")  # noqa: E731
        within = dict(ls="--", c=deep, lw=1.2, marker=mk, ms=2.8, markevery=3, mfc="white", mew=0.9)
        whole = dict(ls="-", c=deep, lw=1.3, marker=mk, ms=2.6, markevery=3)
        for rule, kw in [("oracle", dict(ls=":", c=ORC, lw=1.0)), ("random", dict(ls="--", c=RAND, lw=0.8)),
                         ("sigma_within_bin", within), ("sigma_global", whole)]:
            g = get(rule)
            axB.plot(g.coverage * 100, g.mae, **kw)
        for rule, kw in [("sigma_within_bin", within), ("sigma_global", whole)]:
            g = get(rule)
            axC.plot(g.coverage * 100, g.pearson, **kw)
        axC.axhline(get("sigma_global").pearson.iloc[-1], c=RAND, lw=0.8, ls="--")
    axA.set_xlim(0, 2)
    axA.set_ylim(0, 2)
    axA.set_yticks(np.arange(0, 2.01, 0.5))
    axA.set_xticks(np.arange(0, 2.01, 0.5))
    axA.set_aspect("equal")
    axA.set_anchor("N")
    axA.grid(True)
    axA.set_xlabel(f"Predicted uncertainty, RMV ({UNIT})")
    axA.set_ylabel(f"Observed RMSE ({UNIT})")
    axA.legend(loc="lower right", bbox_to_anchor=(1.08, -0.02), frameon=False, fontsize=5.4, handlelength=1.6,
               labelspacing=0.2, handletextpad=0.4)
    title(axA, "Error-based calibration")
    for ax, yl, ttl in ((axB, (0, 0.9), "Error rejection"), (axC, (0, 1), "Ranking of the kept set")):
        ax.set_xlim(100, 10)
        ax.set_ylim(*yl)
        ax.grid(True)
        ax.set_xlabel("Predictions kept (%)")
        title(ax, ttl)
    axB.set_ylabel(f"MAE of kept ({UNIT})")
    axC.set_ylabel("Pearson r of kept")
    H = [Line2D([], [], c=COL["singles"][0], lw=1.3, marker="o", ms=2.6, label="singles"),
         Line2D([], [], c=COL["doubles"][0], lw=1.3, marker="s", ms=2.6, label="doubles"),
         Line2D([], [], c="#333333", ls="-", lw=1.3, label=r"remove by $\sigma_e$, whole set"),
         Line2D([], [], c="#333333", ls="--", marker="o", ms=2.8, mfc="white", mew=0.9, lw=1.2,
                label=r"remove by $\sigma_e$, within bins of predicted ΔΔG"),
         Line2D([], [], c=RAND, ls="--", lw=0.8, label="random (B) / all predictions (C)"),
         Line2D([], [], c=ORC, ls=":", lw=1.0, label="oracle (B)")]
    fig.canvas.draw()
    pB, pC = axB.get_position(), axC.get_position()
    fig.legend(handles=H, loc="upper center", ncol=3, bbox_to_anchor=((pB.x0 + pC.x1) / 2, pB.y0 - 0.125), frameon=False,
               fontsize=5.8, handlelength=2.6, columnspacing=1.2, labelspacing=0.3)
    for ax_, s in zip((axA, axB, axC), "ABC"):
        letter(fig, ax_, s, 0.45 if s == "A" else 0.42, 0.12)
    save(fig, "Figure_3")


if __name__ == "__main__":
    main()
