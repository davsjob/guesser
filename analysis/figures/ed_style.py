"""Style of the Extended Data figures (Arial, 7 pt, uppercase panel letters); save() goes through the text-overlap check
(ncs_check.save_exact: exact figure size, 600 dpi PNG + vector PDF)."""
import os, sys
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ncs_check
MM = 1 / 25.4
from figpaths import ROOT, DATA, PARTS, A3, AUD  # noqa: E402,F401
SIG, MUC, GREY, INK, PLUM = "#2B5C8F", "#B9BEC4", "#9A9A9A", "#2B2B2B", "#7B4397"
CORE, BOUNDARY, SURFACE, SIGMA = "#B2182B", "#E69F00", "#1B9E9E", "#D95F02"
UNIT = "kcal mol$^{-1}$"
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                     "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "grid.linewidth": 0.4, "grid.alpha": 0.5, "grid.linestyle": ":", "legend.frameon": False})
def letter(fig, ax, t, dx=0.4, dy=0.1):
    fig.canvas.draw(); p = ax.get_position()
    fig.text(p.x0 - dx / fig.get_figwidth(), p.y1 + dy / fig.get_figheight(), t, fontsize=9, fontweight="bold", va="bottom")
def title(ax, t, pad=4): ax.set_title(t, loc="left", fontsize=7.5, pad=pad)
def save(fig, out, name):
    ncs_check.save_exact(fig, f"{out}/{name}", name)
