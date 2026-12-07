"""Extended Data Fig. 3: sigma_e vs the plain 8-seed ensemble spread SD(gamma_s), singles (top) and doubles
(bottom), MegaScale test, forward.
  A  error-based calibration: raw sigma_e, sigma_e x s* (1.708) and SD(gamma_s) x 3.33 (both scales fitted on MegaScale-val), ENCE.
  B  MAE of kept predictions when removing by sigma_e or SD(gamma_s), over the whole set or within bins of predicted ddG;
     random and oracle. C  Pearson r of the kept predictions. Curves: data/coverage_curves_with_sd.csv (sd_coverage_curves.py).
Usage: python ed_fig3_sigma_vs_ensemble_sd.py <pred_dir> <coverage_curves_with_sd.csv> <out_dir>"""
import sys, glob, numpy as np, pandas as pd
from ed_style import *
from matplotlib.lines import Line2D
PRED, CC, OUT = sys.argv[1:4]; NAME = "ed_fig3_sigma_vs_ensemble_sd"; S_E, S_SD = 1.708, 3.33
COL = {"singles": ("#2B5C8F", "#8DB4DC"), "doubles": ("#7B4397", "#C9A6DA")}; SDC, RAND, ORC = "#E07B39", "#7F8C8D", "#555555"
seeds = [pd.read_csv(f) for f in sorted(glob.glob(f"{PRED}/mega_test_predictions_S4*.csv"))]
seeds = [d[d.direction == "Forward"].reset_index(drop=True) for d in seeds]; assert len(seeds) == 8
st = lambda c: np.stack([s[c].values for s in seeds])
v, a, b = np.maximum(st("v"), 1e-6), np.maximum(st("alpha"), 1 + 1e-6), st("beta")
t = seeds[0][["true_ddg", "num_muts"]].copy(); mu = st("pred_ddg"); t["mu"] = mu.mean(0); t["se"] = np.sqrt((b / (v * (a - 1))).mean(0)); t["sd"] = mu.std(0, ddof=1)
cc = pd.read_csv(CC)
def calib(u, err, nb=10):
    q = pd.qcut(u, nb, labels=False, duplicates="drop"); rmv, rmse = [], []
    for k in sorted(np.unique(q)):
        m = q == k; rmv.append(np.sqrt(np.mean(u[m] ** 2))); rmse.append(np.sqrt(np.mean(err[m] ** 2)))
    rmv, rmse = np.array(rmv), np.array(rmse); return rmv, rmse, np.mean(np.abs(rmv - rmse) / rmv)
fig, axs = plt.subplots(2, 3, figsize=(180 * MM, 122 * MM), gridspec_kw=dict(hspace=0.45, wspace=0.42, left=0.09, right=0.985, top=0.9, bottom=0.17))
out = {}
for r, (setn, mk, d) in enumerate([("singles", "o", t[t.num_muts == 1]), ("doubles", "s", t[t.num_muts == 2])]):
    deep, light = COL[setn]; lab = setn.capitalize(); err = (d.true_ddg - d.mu).values
    ax = axs[r, 0]; ax.plot([0, 2], [0, 2], ls="--", c=INK, lw=0.8); ax.text(1.62, 1.86, "$y = x$", fontsize=6, ha="right")
    for u, c, ls, m_, name in [(d.se.values, light, ":", mk, r"raw $\sigma_e$"), (S_E * d.se.values, deep, "-", mk, r"$\sigma_e$ × 1.71"),
                               (S_SD * d.sd.values, SDC, "-", "D", r"SD($\gamma_s$) × 3.33")]:
        rmv, rmse, e = calib(u, err); out[(setn, name)] = round(e, 2)
        ax.plot(rmv, rmse, ls=ls, marker=m_, c=c, ms=2.6, lw=1.1, label=f"{name}, ENCE {e:.2f}")
    ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.set_aspect("equal"); ax.grid(True); ax.set_ylabel(f"RMSE ({UNIT})")
    ax.set_title(lab, loc="left", fontsize=7, pad=3); ax.legend(loc="lower right", bbox_to_anchor=(1.07, -0.03), fontsize=5.5, handlelength=1.0, labelspacing=0.2, handletextpad=0.4)
    if r == 1: ax.set_xlabel(f"Predicted uncertainty, RMV ({UNIT})")
    c = cc[cc.set == setn]; get = lambda rule: c[c.rule == rule].sort_values("coverage")
    STY = [("sigma_global", dict(ls="-", c=deep, lw=1.4, marker=mk, ms=2.8, markevery=3)),
           ("sigma_within_bin", dict(ls="--", c=deep, lw=1.2, marker=mk, ms=3, markevery=3, mfc="white", mew=0.9)),
           ("sd_global", dict(ls="-", c=SDC, lw=1.2, marker="D", ms=2.4, markevery=3)),
           ("sd_within_bin", dict(ls="--", c=SDC, lw=1.1, marker="D", ms=2.6, markevery=3, mfc="white", mew=0.9))]
    ax = axs[r, 1]
    for rule, kw in [("oracle", dict(ls=":", c=ORC, lw=1.1)), ("random", dict(ls="--", c=RAND, lw=0.8))] + STY:
        g = get(rule); ax.plot(g.coverage * 100, g.mae, **kw)
    ax.set_xlim(100, 10); ax.set_ylim(0, None); ax.grid(True); ax.set_ylabel(f"MAE of kept predictions ({UNIT})"); ax.set_title(lab, loc="left", fontsize=7, pad=3)
    ax = axs[r, 2]
    for rule, kw in STY: g = get(rule); ax.plot(g.coverage * 100, g.pearson, **kw)
    ax.axhline(get("sigma_global").pearson.iloc[-1], c=RAND, lw=0.8, ls="--")
    ax.set_xlim(100, 10); ax.set_ylim(0, 1); ax.grid(True); ax.set_ylabel("Pearson r of kept predictions"); ax.set_title(lab, loc="left", fontsize=7, pad=3)
    if r == 1:
        for j in (1, 2): axs[r, j].set_xlabel("Predictions kept (%)")
for j, ttl in enumerate(["Error-based calibration", "Error rejection", "Ranking of the kept set"]):
    ax = axs[0, j]; ax.text(-0.3 if j else -0.42, 1.2, "ABC"[j], transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
    ax.text(-0.05 if j else -0.2, 1.2, ttl, transform=ax.transAxes, fontsize=7.5, va="bottom")
H = [Line2D([], [], c="#2B5C8F", ls="-", lw=1.4, label=r"remove by $\sigma_e$ (evidential)"), Line2D([], [], c=SDC, ls="-", lw=1.4, label=r"remove by SD($\gamma_s$) (8-seed spread)"),
     Line2D([], [], c="#333333", ls="-", lw=1.2, label="whole set"), Line2D([], [], c="#333333", ls="--", marker="o", ms=3, mfc="white", lw=1.1, label="within bins of predicted ΔΔG"),
     Line2D([], [], c=RAND, ls="--", lw=0.8, label="random (B) / all predictions (C)"), Line2D([], [], c=ORC, ls=":", lw=1.1, label="oracle (B)")]
fig.legend(handles=H, loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.0), fontsize=6, handlelength=2.6, columnspacing=1.4)
save(fig, OUT, NAME); print(out)
