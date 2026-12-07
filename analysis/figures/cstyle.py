"""Shared style of the main figures (Arial, 7 pt, uppercase panel letters)."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
MM = 1 / 25.4
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figpaths import A3, PARTS  # noqa: E402,F401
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
    for ext in ("png", "pdf"): fig.savefig(f"{out}/{name}.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.05)
# If Arial is not installed (Linux build VM), use the metric-compatible Liberation Sans for math text too.
from matplotlib import font_manager as _fm
if not any(f.name == "Arial" for f in _fm.fontManager.ttflist):
    mpl.rcParams.update({"mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold"})
