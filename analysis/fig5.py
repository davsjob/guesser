"""Fig. 5: burial-dependent stability rules (mu) and where the model is unsure (log sigma_e).
Singles, mutation IG, ensemble means. Reads attribution/{rule_curves,classes}.csv and numbers.json (attributions.py).
The figure width is set so that the tight-cropped output is exactly 180 mm wide; text check on the cropped area."""
import io
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from common import ATTR, PAPER, style, check_text

CORE, BOUNDARY, SURFACE = "#B2182B", "#E08E0B", "#1B8A8A"      # Fig. 5 keeps its own palette
SIGMA, GREY, LIGHT = "#D95F02", "#8C8C8C", "#D9D9D9"
FULL_W = 7.2


def panel(ax, t, x, y):
    ax.text(x, y, t, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def main():
    style("fig5")
    rc = pd.read_csv(ATTR / "rule_curves.csv")
    cl = pd.read_csv(ATTR / "classes.csv").set_index("cls")
    kn = json.load(open(ATTR / "numbers.json"))
    share, cls_sig = kn["site share of var(log sigma_e)"], kn["class sigma"]
    BUR = [("core", CORE), ("boundary", BOUNDARY), ("surface", SURFACE)]
    rules = [("Hydrophobicity", "Δ hydrophobicity (KD)", "Buried hydrophobic loss"),
             ("pack", "Δ volume (Å³)", "Packing (volume + clashes + VdW)"),
             ("Polar Solvation", "Δ polar solvation\n(kcal mol$^{-1}$)", "Burying polar groups"),
             ("Electrostatics", "Δ electrostatic energy\n(kcal mol$^{-1}$)", "Electrostatics")]
    fig = plt.figure(figsize=(FULL_W, 6.1))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.25], hspace=1.0, wspace=0.42)
    # A, B: response curves of mu and log sigma_e attribution against the feature change, by burial
    for j, (feat, xl, ttl) in enumerate(rules):
        for i, (col, ylab) in enumerate([("mu", "attribution to μ\n(kcal mol$^{-1}$)"), ("sig", "attribution to log σ$_e$")]):
            ax = fig.add_subplot(gs[i, j])
            for b, c in BUR:
                g = rc[(rc.bur == b) & (rc.feature == feat)].sort_values("dx")
                ax.plot(g.dx, g[col], "-o", c=c, ms=2.2, lw=1.1, label=b)
            ax.axhline(0, c="k", lw=0.5); ax.axvline(0, c=LIGHT, lw=0.5, zorder=0)
            if i == 0: ax.set_title(ttl, fontsize=6.8, pad=3)
            if j == 0: ax.set_ylabel(ylab); panel(ax, "AB"[i], -0.42, 1.08)
            if i == 1: ax.set_xlabel(xl)
            if i == 0 and j == 0: ax.legend(loc="upper right", handlelength=1.2)
            if i == 1: ax.set_ylim(-0.32, 0.6)
    # C: site vs substitution share of var(log sigma_e), 95% protein-bootstrap CI
    sub = gs[2, :].subgridspec(1, 4, width_ratios=[0.55, 1.05, 2.3, 0.85], wspace=0.12)
    ax = fig.add_subplot(sub[0]); panel(ax, "C", -0.75, 1.04)
    sb = [share["singles"]["share"], share["doubles"]["share"]]
    ci = [share["singles"]["ci"], share["doubles"]["ci"]]
    ax.bar([0, 1], sb, 0.6, color=GREY, label="site (burial)")
    ax.bar([0, 1], [1 - x for x in sb], 0.6, bottom=sb, color=SIGMA, label="substitution")
    ax.errorbar([0, 1], sb, yerr=[[v - c[0] for v, c in zip(sb, ci)], [c[1] - v for v, c in zip(sb, ci)]], fmt="none",
                ecolor="k", elinewidth=0.7, capsize=2.0, zorder=4)
    for x, v, c in zip([0, 1], sb, ci):   # labels kept clear of the CI bar
        ax.text(x, min(v / 2, c[0] / 2), f"{v:.0%}", ha="center", va="center", color="white", fontsize=6.5)
        ax.text(x, max(v + (1 - v) / 2, (1 + c[1]) / 2 + 0.02), f"{1-v:.0%}", ha="center", va="center", color="white", fontsize=6.5)
    ax.set(xticks=[0, 1], xticklabels=["singles", "doubles"], ylabel="share of var(log σ$_e$)", ylim=(0, 1))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, handlelength=1,
              title="error bar: 95% CI\n(protein bootstrap)", title_fontsize=5.3)
    # D: class signatures of mu attribution
    order = ["to Pro", "hydrophobic→polar", "charge introduced", "to Gly", "from Gly", "hydrophobic→hydrophobic",
             "charge reversal", "charge removed"]
    feats = ["Hydrophobicity", "Polar Solvation", "Volume", "VdW Clashes", "VdW Energy", "Electrostatics",
             "Hydrogen Bonds", "Cyclic", "Backbone Entropy"]
    short = ["Hydrophob.", "Polar solv.", "Volume", "Clashes", "VdW en.", "Electrost.", "H-bonds", "Cyclic", "BB entropy"]
    axD = fig.add_subplot(sub[2]); axE = fig.add_subplot(sub[3])
    X = cl.loc[order, ["mu:" + f for f in feats]].values
    im = axD.imshow(X, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    axD.set_yticks(range(len(order)), [f"{o} ({int(cl.loc[o, 'n']):,})" for o in order], fontsize=5.8)
    axD.set_xticks(range(len(feats)), short, rotation=45, ha="right", fontsize=5.8)
    for (r, c), v in np.ndenumerate(X):
        if abs(v) >= 0.1:
            axD.text(c, r, f"{v:+.2f}".replace("+", ""), ha="center", va="center", fontsize=4.8,
                     color="white" if abs(v) > 0.4 else "k")
    cax = axD.inset_axes([0.30, 1.05, 0.40, 0.035]); cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cax.xaxis.set_ticks_position("top"); cb.set_label("attribution to μ (kcal mol$^{-1}$)", fontsize=5.5, labelpad=2)
    cax.xaxis.set_label_position("top"); cb.ax.tick_params(labelsize=5)
    panel(axD, "D", -0.5, 1.04)
    # E: uncertainty added by the substitution itself = class mean of g - g0 (all 23 features), 95% protein-bootstrap CI
    tot = np.array([cls_sig[o]["mean_gm"] for o in order])
    lo = np.array([cls_sig[o]["mean_gm_ci"][0] for o in order]); hi = np.array([cls_sig[o]["mean_gm_ci"][1] for o in order])
    axE.barh(range(len(order)), tot, color=[SIGMA if v > 0 else LIGHT for v in tot], height=0.65)
    axE.errorbar(tot, range(len(order)), xerr=[tot - lo, hi - tot], fmt="none", ecolor="k", elinewidth=0.5, capsize=1.2)
    for r, o in enumerate(order):
        top = cl.loc[o, ["sig:" + f for f in feats]].astype(float).idxmax()[4:]
        axE.text(max(hi[r], 0) + 0.05, r, f"{tot[r]:+.2f} ({short[feats.index(top)]})", va="center", fontsize=5.6, color="#333333")
    axE.axvline(0, c="k", lw=0.5); axE.set_yticks(range(len(order)), []); axE.set(xlabel="added log σ$_e$ (mutation part)")
    axE.set_xlim(right=1.45); axE.set_ylim(len(order) - 0.5, -0.5); panel(axE, "E", -0.05, 1.04); axE.tick_params(axis="y", length=0)
    # width: scale the figure width until the tight crop (pad 0.08 in) of the saved 600 dpi PNG is 180 mm
    for _ in range(8):
        buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.08, dpi=600)
        w_mm = Image.open(buf).size[0] / 600 * 25.4
        if abs(w_mm - 180) < 0.1: break
        fig.set_size_inches(fig.get_figwidth() + (180 - w_mm) / 25.4, fig.get_figheight())
    fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer()).padded(0.08)
    check_text(fig, "Figure_5", bbox_inches=bb)
    for ext in ("pdf", "png"):
        fig.savefig(PAPER / f"Figure_5.{ext}", bbox_inches="tight", pad_inches=0.08, dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
