"""Shared code of the analysis: paths, the ensemble loader, metrics and the figure style.

    GUESSER_DATA     the downloaded data folder (default: <repo>/data), layout:
        predictions/<dataset>_predictions_S<seed>.csv   per-member predictions (8 seeds, Forward + Reverse rows)
        explanations/<dataset>_explanations.h5          ensemble Integrated-Gradients explanations
        ablations/<config>/<dataset>_predictions_S<seed>.csv   ablation runs (Table S5, Extended Data Fig. 2)
        reference/megascale_singles_lookup.json         measured single-mutant ddG (for non-additivity)
        reference/pdb_checks/2k5h.pdb                    2K5H for the structure renders
        pdb/megascale/*.pdb                              MegaScale structures
    GUESSER_RESULTS  output folder (default: <repo>/results), layout:
        cache/          per-variant arrays from the explanation files (attributions.py)
        attribution/    attribution tables and numbers (attributions.py)
        intermediate/   inputs shared between figure scripts, Fig. 1 components, the text-overlap report
        paper/          Figure_1-5, Extended_Data_Figure_1-6, Table_1, Supplementary_Table_S3-S7, key_numbers.json
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = Path(os.environ.get("GUESSER_DATA", REPO / "data")).resolve()
RESULTS = Path(os.environ.get("GUESSER_RESULTS", REPO / "results")).resolve()
PRED_DIR, EXPL_DIR, REF_DIR = DATA / "predictions", DATA / "explanations", DATA / "reference"
CACHE, ATTR, INTER, PAPER = RESULTS / "cache", RESULTS / "attribution", RESULTS / "intermediate", RESULTS / "paper"
ASSETS = HERE / "assets"
for _d in (CACHE, ATTR, INTER, PAPER):
    _d.mkdir(parents=True, exist_ok=True)

S_STAR = 1.708          # sigma_e scale fitted on MegaScale-val (Eq. scale)
S_SD = 3.33             # the same fit for the seed spread SD(gamma_s)
UNIT = "kcal mol$^{-1}$"
FEATURES = ["Hydrophobicity", "Volume", "Charge", "H_Bond_Donors", "H_Bond_Acceptors", "Entropy", "Polarizability",
            "Aromatic", "Sulfur", "Branched", "Cyclic", "SASA", "Disulfide bonds", "Hydrogen Bonds", "Electrostatics",
            "VdW Clashes", "Polar Solvation", "Hydrophobic Solvation", "VdW Energy", "Backbone Entropy",
            "Side Chain Entropy", "Peptide Bond Violations", "Rotamer Violation"]


# ---------------------------------------------------------------------------------------------- ensemble
def pred_files(ds):
    files = sorted(PRED_DIR.glob(f"{ds}_predictions_S*.csv"))
    if len(files) != 8:
        raise FileNotFoundError(f"expected 8 {ds}_predictions_S*.csv in {PRED_DIR}, found {len(files)} (set GUESSER_DATA)")
    return files


def members(ds, direction="Forward"):
    """The 8 per-member prediction tables of a dataset (one direction), rows aligned."""
    seeds = [pd.read_csv(f) for f in pred_files(ds)]
    seeds = [d[d.direction == direction].reset_index(drop=True) for d in seeds]
    for d in seeds[1:]:
        assert (d.mutation.values == seeds[0].mutation.values).all()
    return seeds


def ensemble(ds):
    """Per-variant ensemble quantities (forward rows), with s = member:
    mu = mean_s mu_s; sigma_e = sqrt(mean_s beta/(nu(alpha-1))); sigma_a = sqrt(mean_s beta/(alpha-1));
    inv_phi = mean_s 1/(2 nu + alpha); sd = SD_s(mu_s) (ddof 1)."""
    seeds = members(ds)
    st = lambda c: np.stack([s[c].values for s in seeds])  # noqa: E731
    v, a, b, mu = st("v").clip(1e-6), st("alpha").clip(1 + 1e-6), st("beta").clip(1e-6), st("pred_ddg")
    e = seeds[0][["pdb", "mutation", "true_ddg", "num_muts"]].copy()
    e["mu"] = mu.mean(0)
    e["sigma_e"] = np.sqrt((b / (v * (a - 1))).mean(0))
    e["sigma_a"] = np.sqrt((b / (a - 1)).mean(0))
    e["inv_phi"] = (1 / (2 * v + a)).mean(0)
    e["sd"] = mu.std(0, ddof=1)
    e["err"] = e.mu - e.true_ddg
    e["abs_err"] = e.err.abs()
    e["protein"] = e.pdb.str.replace(".pdb", "", regex=False)
    return e


# ---------------------------------------------------------------------------------------------- metrics
def rmse_rmv(u, err, nb=10):
    """Error-based calibration over nb equal-count bins of u: RMV, RMSE per bin and ENCE."""
    q = pd.qcut(u, nb, labels=False, duplicates="drop")
    rmv = np.array([np.sqrt(np.mean(u[q == k] ** 2)) for k in sorted(np.unique(q))])
    rmse = np.array([np.sqrt(np.mean(err[q == k] ** 2)) for k in sorted(np.unique(q))])
    return rmv, rmse, np.mean(np.abs(rmv - rmse) / rmv)


def auco(s, e):
    """Area between the error-retention curve of s and the oracle, over random minus oracle (0 oracle, 1 random)."""
    trapz = getattr(np, "trapezoid", None) or np.trapz
    e = np.abs(e)
    fr = np.linspace(1, 0.05, 20)

    def curve(order):
        return np.array([e[order[: max(1, int(round(f * len(e))))]].mean() for f in fr])
    c, o, r = curve(np.argsort(s)), curve(np.argsort(e)), np.full_like(fr, e.mean())
    return trapz(c - o, fr[::-1]) / trapz(r - o, fr[::-1])


EDGES = [-np.inf, -0.5, 0.5, 1.5, 3.0, np.inf]     # bins of predicted ddG for within-bin filtering
COVERAGE = np.round(np.arange(0.10, 1.0001, 0.05), 2)


def ddg_bins(pred, nmin=40):
    """Bin index of each prediction (EDGES); bins with < nmin variants are merged into a neighbour. Returns (bins, labels)."""
    b = np.digitize(pred, EDGES[1:-1], right=True)
    labels = []
    for i in range(len(EDGES) - 1):
        lo, hi = EDGES[i], EDGES[i + 1]
        labels.append(f"<={hi:g}" if np.isinf(lo) else (f">{lo:g}" if np.isinf(hi) else f"{lo:g}..{hi:g}"))
    while True:
        counts = np.bincount(b, minlength=len(labels))
        small = [i for i, c in enumerate(counts) if c < nmin]
        if not small or len(labels) == 1:
            return b, labels
        i = small[0]
        j = i - 1 if i == len(labels) - 1 else i + 1
        lo, hi = min(i, j), max(i, j)
        labels[lo] = f"{labels[lo]}+{labels[hi]}"
        del labels[hi]
        b[b == hi] = lo
        b[b > hi] -= 1


def keep_mask(score, c, groups=None):
    """Keep the fraction c with the lowest score, over the whole set or within each group."""
    n = len(score)
    keep = np.zeros(n, bool)
    if groups is None:
        keep[np.argsort(score, kind="stable")[: int(np.ceil(c * n))]] = True
        return keep
    for g in np.unique(groups):
        gi = np.where(groups == g)[0]
        keep[gi[np.argsort(score[gi], kind="stable")[: int(np.ceil(c * len(gi)))]]] = True
    return keep


def coverage_curves(d, cols=(("sigma", "sigma_e"),)):
    """MAE and Pearson r of the kept predictions vs fraction kept, for each score removed over the whole set or within
    bins of predicted ddG; plus random and oracle. d: ensemble rows of one set."""
    d = d.reset_index(drop=True)
    bins = ddg_bins(d.mu.values)[0]
    rows = []
    rules = {f"{n}_{m}": (d[c].values, g) for n, c in cols for m, g in (("global", None), ("within_bin", bins))}
    rules["oracle"] = (d.abs_err.values, None)
    for r, (sc, gr) in rules.items():
        for c in COVERAGE:
            s = d[keep_mask(sc, c, gr)]
            rows.append(dict(rule=r, coverage=c, mae=s.abs_err.mean(), pearson=np.corrcoef(s.mu, s.true_ddg)[0, 1]))
    rows += [dict(rule="random", coverage=c, mae=d.abs_err.mean(), pearson=np.nan) for c in COVERAGE]
    return pd.DataFrame(rows)


def protein_resamples(groups, n, rng):
    """Row indices of n protein-cluster bootstrap resamples (proteins drawn with replacement)."""
    groups = np.asarray(groups)
    u = np.unique(groups)
    by = {p: np.where(groups == p)[0] for p in u}
    for _ in range(n):
        yield np.concatenate([by[p] for p in rng.choice(u, len(u))])


def ci95(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def r3(x):
    return None if x is None or not np.isfinite(float(x)) else round(float(x), 3)


def spearman(a, b):
    return np.corrcoef(pd.Series(a).rank().values, pd.Series(b).rank().values)[0, 1]


def dump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float))


# ---------------------------------------------------------------------------------------------- figure style
MM = 1 / 25.4
SIG, MUC, GREY, INK, PLUM = "#2B5C8F", "#B9BEC4", "#9A9A9A", "#2B2B2B", "#7B4397"
CORE, BOUNDARY, SURFACE, SIGMA = "#B2182B", "#E69F00", "#1B9E9E", "#D95F02"
FIREPROT = "#2A9D8F"
FONT = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"}
BASE = {"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
        "grid.linewidth": 0.4, "grid.alpha": 0.5, "grid.linestyle": ":", "legend.frameon": False}
STYLES = {
    "base": BASE,                                           # Figs. 2-3, Extended Data
    "fig4": dict(BASE, **{"grid.alpha": 0.45}),
    "fig5": {"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
             "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
             "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
             "legend.frameon": False, "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42},
    "fig1": {"font.size": 6, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6},
}


def style(kind="base"):
    """Reset matplotlib to its defaults and apply one of STYLES (Arial; Liberation Sans where Arial is missing)."""
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import font_manager
    mpl.rc_file_defaults()
    mpl.rcParams.update(dict(FONT, **STYLES[kind]))
    if not any(f.name == "Arial" for f in font_manager.fontManager.ttflist):
        mpl.rcParams.update({"mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                             "mathtext.bf": "Liberation Sans:bold"})


def letter(fig, ax, t, dx=0.4, dy=0.1):
    """Panel letter dx, dy inches left of / above the axes' top-left corner."""
    fig.canvas.draw()
    p = ax.get_position()
    fig.text(p.x0 - dx / fig.get_figwidth(), p.y1 + dy / fig.get_figheight(), t, fontsize=9, fontweight="bold", va="bottom")


def title(ax, t, pad=4):
    ax.set_title(t, loc="left", fontsize=7.5, pad=pad)


def check_text(fig, name, bbox_inches=None, tol=0.15):
    """Text-overlap and clipping check at final size: every drawn text box (shrunk by tol mm) is tested against every
    other (rotated texts as rotated rectangles) and against the saved area. Results go to intermediate/overlap_report.json."""
    import matplotlib.text as mtext
    drawn, orig = [], mtext.Text.draw

    def rec(self, renderer):
        orig(self, renderer)
        if self.get_visible() and self.get_text().strip() and (self.get_alpha() is None or self.get_alpha() > 0):
            try:
                drawn.append((self, self.get_window_extent(renderer)))
            except Exception:
                pass
    mtext.Text.draw = rec
    try:
        fig.canvas.draw()
    finally:
        mtext.Text.draw = orig
    px = 25.4 / fig.dpi
    W, H = fig.get_size_inches() * 25.4
    if bbox_inches is not None:
        x0, y0, x1, y1 = (bbox_inches.x0 * 25.4, bbox_inches.y0 * 25.4, bbox_inches.x1 * 25.4, bbox_inches.y1 * 25.4)
    else:
        x0, y0, x1, y1 = 0, 0, W, H
    boxes, polys = [], []
    r = fig.canvas.get_renderer()
    for t, b in drawn:
        boxes.append((t.get_text().replace("\n", " ")[:40], b.x0 * px + tol, b.y0 * px + tol, b.x1 * px - tol, b.y1 * px - tol))
        if t.get_rotation() % 180 in (0, 90):
            polys.append(None)
            continue
        rot = t.get_rotation()
        t.set_rotation(0)
        u = t.get_window_extent(r)
        t.set_rotation(rot)
        w, h = u.width * px / 2 - tol, u.height * px / 2 - tol
        c = np.array([(b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2]) * px
        th = np.deg2rad(rot)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        polys.append(c + (R @ np.array([[-w, -h], [w, -h], [w, h], [-w, h]]).T).T)

    def poly(k):
        if polys[k] is not None:
            return polys[k]
        _, a, b_, c_, d = boxes[k]
        return np.array([[a, b_], [c_, b_], [c_, d], [a, d]])

    def sat(P, Q):
        for G in (P, Q):
            for k in range(4):
                e = G[(k + 1) % 4] - G[k]
                n = np.array([-e[1], e[0]])
                p, q = P @ n, Q @ n
                if min(p.max(), q.max()) - max(p.min(), q.min()) <= 0:
                    return False
        return True
    ov = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if min(a[3], b[3]) - max(a[1], b[1]) > 0 and min(a[4], b[4]) - max(a[2], b[2]) > 0 and a[0] and b[0]:
                if (polys[i] is None and polys[j] is None) or sat(poly(i), poly(j)):
                    ov.append([a[0], b[0]])
    cl = [b[0] for b in boxes if b[1] < x0 - 1e-6 or b[3] > x1 + 1e-6 or b[2] < y0 - 1e-6 or b[4] > y1 + 1e-6]
    rep = dict(size_mm=[round(x1 - x0, 1), round(y1 - y0, 1)], n_texts=len(boxes), n_overlaps=len(ov), overlaps=ov,
               n_clipped=len(cl), clipped=cl)
    p = INTER / "overlap_report.json"
    allr = json.loads(p.read_text()) if p.exists() else {}
    allr[name] = rep
    dump(allr, p)
    print(f"[check] {name}: {rep['size_mm'][0]} x {rep['size_mm'][1]} mm, {len(boxes)} texts, {len(ov)} overlaps, {len(cl)} clipped")
    return rep


def save(fig, name, dpi=600):
    """Check the text, then save results/paper/<name>.pdf and .png at the figure's own size."""
    check_text(fig, name)
    for ext in ("pdf", "png"):
        fig.savefig(PAPER / f"{name}.{ext}", dpi=dpi)
