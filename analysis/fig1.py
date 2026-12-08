"""Fig. 1: overview. One draw function per component, all geometry in mm, slots from assets/fig1_layout.json.

Each component is drawn by draw(fig, slot, D), slot = {x, y, w, h} in mm from the figure's top-left. The same function draws
a component file (a figure the size of its slot, results/paper/Figure_1_components/) and its slot in the composite, so both
are vector and identical. Figure_1.pptx places the component PNGs at the same positions with editable panel letters
(skipped without python-pptx). The example is 2K5H L40D (sequence position 40 = PDB L74); sigma_e is shown raw and
calibrated (x s*, s* = 1.708). The structure is rendered with PyMOL when it is installed (render()), else assets/ is used."""
import ast
import json
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd  # noqa: F401
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.colors import TwoSlopeNorm, Normalize, LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
from common import ASSETS, INTER, PAPER, REF_DIR, ensemble, style, check_text

style("fig1")

# ---- one type scale, one line-weight family, one set of greys ----
FS_LETTER, FS_TITLE, FS_LABEL, FS_TICK, FS_SMALL = 8, 7, 6, 5.5, 5   # FS_SMALL: heatmap ticks (cells are 1.55 mm)
LW_THIN, LW, LW_BOLD = 0.4, 0.6, 0.8                                   # pt
INK, GREY, LGREY, XGREY = "#2B2B2B", "#6B6B6B", "#9A9A9A", "#C8C8C8"   # text, notes/arrows, outside nodes, outside edges
EDGE, FILL, PANEL_BG, PANEL_EC = "#7F9DBF", "#EAF1F9", "#F7FAFD", "#B9CCE2"
NODE = "#C9DCF0"
MUT = "#D7303A"
SIGMA = "#D95F02"
BLUES = LinearSegmentedColormap.from_list("b", ["#F3F7FC", "#C9DCF0", "#8DB4DC", "#4A84BF", "#1F5A99", "#0E3A6B"])
SIG_CMAP = LinearSegmentedColormap.from_list("sig", ["#FFF5EB", "#FDBE85", "#F0802B", SIGMA, "#7F2704"])
DASH = (0, (3, 2))
ARROW_L = 5.5                                                          # mm, every short arrow in the pipeline
MM = 1 / 25.4
S_STAR = 1.708                                                         # sigma_e scale fitted on MegaScale-val singles
PT = 25.4 / 72                                                         # mm per point
AH = 6                                                                 # arrowhead mutation_scale


# ------------------------------------------------------------------------------------------------- helpers
def fig_mm(fig):
    w, h = fig.get_size_inches(); return w * 25.4, h * 25.4


def canvas(fig, slot, name):
    FW, FH = fig_mm(fig)
    ax = fig.add_axes([slot["x"] / FW, 1 - (slot["y"] + slot["h"]) / FH, slot["w"] / FW, slot["h"] / FH], label=name)
    ax.set_xlim(0, slot["w"]); ax.set_ylim(0, slot["h"]); ax.axis("off"); ax.patch.set_visible(False)
    return ax


def inset(fig, slot, lx, ly, lw, lh, name):
    """Real axes at local (lx, ly) [mm, y up from the slot's lower-left], size lw x lh mm."""
    FW, FH = fig_mm(fig)
    x0 = slot["x"] + lx; y0 = FH - (slot["y"] + slot["h"]) + ly
    return fig.add_axes([x0 / FW, y0 / FH, lw / FW, lh / FH], label=name)


def unclip(ax):
    for a in ax.get_children():
        try: a.set_clip_on(False)
        except Exception: pass


def rbox(ax, x, y, w, h, fc=FILL, ec=EDGE, lw=LW, ls="-", z=2, r=0.8):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p); return p


def arrow(ax, p0, p1, c=GREY, lw=LW_BOLD, z=4, ls="-"):
    a = ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", lw=lw, color=c, shrinkA=0, shrinkB=0,
                                                         mutation_scale=AH, ls=ls), zorder=z)
    return dict(artist=a, p0=tuple(map(float, p0)), p1=tuple(map(float, p1)), L=float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])))


def heat_grid(ax, x, y, M, cw, ch, z=3):
    n, m = M.shape
    for i in range(n):
        for j in range(m):
            ax.add_patch(Rectangle((x + j * cw, y + (n - 1 - i) * ch), cw, ch, fc=BLUES(M[i, j]), ec="white", lw=LW_THIN, zorder=z))
    return ax.add_patch(Rectangle((x, y), m * cw, n * ch, fc="none", ec=EDGE, lw=LW, zorder=z + 1))


def two_line(ax, cx, cy, t1, t2, fs1=FS_LABEL, fs2=FS_LABEL, c2=GREY, gap=0.35, z=6):
    """Title over a grey sub-line, the pair centred on (cx, cy)."""
    a = ax.text(cx, cy + gap, t1, ha="center", va="bottom", fontsize=fs1, color=INK, zorder=z)
    b = ax.text(cx, cy - gap, t2, ha="center", va="top", fontsize=fs2, color=c2, zorder=z)
    return [a, b]


TEMPL = json.load(open(ASSETS / "fig1_graph_geom.json"))
NODE_PX = 20                                                            # template node radius (px)


def template_extent(key, nodes_only=False):
    G = TEMPL[key]; N = G["nodes"]; reds = [i for i, n_ in enumerate(N) if n_[0] == "red"]
    keep = range(len(N)) if not nodes_only else [i for i, n_ in enumerate(N) if n_[0] != "white"]
    e = [(N[i][1] - NODE_PX, N[i][2] - NODE_PX, N[i][1] + NODE_PX, N[i][2] + NODE_PX) for i in keep]
    if not nodes_only:
        e += [(N[i][1] - r, N[i][2] - r, N[i][1] + r, N[i][2] + r) for i, r in zip(reds, G["cut_r"])]
    e = np.array(e); return e[:, 0].min(), e[:, 1].min(), e[:, 2].max(), e[:, 3].max()


def template_graph(ax, cx, cy, key, s):
    """Template graph (assets/fig1_graph_geom.json, node/edge geometry traced from hand-drawn templates; pixel coords, y down) scaled by s mm/px, its
    full extent (nodes and 9 A circles) centred on (cx, cy)."""
    G = TEMPL[key]; N = G["nodes"]; reds = [i for i, n_ in enumerate(N) if n_[0] == "red"]
    x0, y0, x1, y1 = template_extent(key); ctr = ((x0 + x1) / 2, (y0 + y1) / 2)
    T = lambda i: (cx + (N[i][1] - ctr[0]) * s, cy - (N[i][2] - ctr[1]) * s)
    ing = {i for i, n_ in enumerate(N) if n_[0] != "white"}
    for i, r_ in zip(reds, G["cut_r"]):
        ax.add_patch(Circle(T(i), r_ * s, fc="none", ec=LGREY, lw=LW_THIN, ls=(0, (2, 1.5)), zorder=2))
    for a_, b_ in G["edges"]:
        inside = a_ in ing and b_ in ing
        ax.plot(*zip(T(a_), T(b_)), c=INK if inside else XGREY, lw=LW if inside else LW_THIN, zorder=3, solid_capstyle="round")
    for i, n_ in enumerate(N):
        fc, ec, rr = {"red": (MUT, MUT, 1.1), "blue": (NODE, EDGE, 1.0), "white": ("white", LGREY, 1.0)}[n_[0]]
        ax.add_patch(Circle(T(i), NODE_PX * s * rr, fc=fc, ec=ec, lw=LW if n_[0] != "white" else LW_THIN,
                            zorder=5 if n_[0] == "red" else 4))
    return (x1 - x0) * s, (y1 - y0) * s


def mini_graph(ax, cx, cy, r_cut, mut_fc):
    """WT / MT input graph: the single-mutant template (graph nodes only) inside its 9 A circle, centred on (cx, cy)."""
    G = TEMPL["single"]; N = G["nodes"]; inn = [i for i, n_ in enumerate(N) if n_[0] != "white"]
    red = [i for i in inn if N[i][0] == "red"][0]
    s = r_cut / G["cut_r"][0]
    T = lambda i: (cx + (N[i][1] - N[red][1]) * s, cy - (N[i][2] - N[red][2]) * s)
    ax.add_patch(Circle((cx, cy), r_cut, fc="none", ec=LGREY, lw=LW_THIN, ls=(0, (2, 1.5)), zorder=2))
    for a_, b_ in G["edges"]:
        if a_ in inn and b_ in inn: ax.plot(*zip(T(a_), T(b_)), c=INK, lw=LW, zorder=3)
    for i in inn:
        if N[i][0] == "red": ax.add_patch(Circle(T(i), NODE_PX * s * 1.15, fc=mut_fc, ec=MUT, lw=LW_BOLD, zorder=6))
        else: ax.add_patch(Circle(T(i), NODE_PX * s, fc=NODE, ec=EDGE, lw=LW, zorder=4))


# ------------------------------------------------------------------------------------------------- data
T3 = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K",
          MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")
AA = list("ACDEFGHIKLMNPQRSTVWY")
U, SITE, WIN, EX_MT = "sigma_e", 40, (33, 46), "D"
NICE = {"H_Bond_Donors": "H-bond donors", "H_Bond_Acceptors": "H-bond acceptors", "VdW Clashes": "VdW clashes",
        "Polar Solvation": "Polar solvation", "Hydrophobic Solvation": "Hydrophobic solv.", "VdW Energy": "VdW energy",
        "Hydrogen Bonds": "Hydrogen bonds", "Backbone Entropy": "Backbone entropy", "Side Chain Entropy": "Side-chain entropy",
        "Peptide Bond Violations": "Peptide-bond viol.", "Rotamer Violation": "Rotamer violations"}


def load_data(t):
    """Panel C heatmap window and the panel D example (2K5H L40D) with consistency checks."""
    IG = np.load(INTER / "2k5h_pos40_ig.npz", allow_pickle=True)
    k = t[(t.pdb == "2K5H.pdb") & (t.num_muts == 1)].copy(); mm_ = k.mutation.map(ast.literal_eval)
    k["pos"] = mm_.map(lambda m: m[0][2]); k["wt"] = mm_.map(lambda m: T3[m[0][1]]); k["mt"] = mm_.map(lambda m: T3[m[0][3]])
    w = k[(k.pos >= WIN[0]) & (k.pos <= WIN[1])]; cols = list(range(WIN[0], WIN[1] + 1)); wt_of = w.groupby("pos").wt.first()

    def mat(col):
        Mx = np.full((len(AA), len(cols)), np.nan)
        for r in w.itertuples(): Mx[AA.index(r.mt), cols.index(r.pos)] = getattr(r, col)
        return Mx
    nums = dict(C_window=f"{wt_of[WIN[0]]}{WIN[0]}-{wt_of[WIN[1]]}{WIN[1]}", C_n_variants=len(w))
    FEAT = [str(x) for x in IG["feature_names"]]; MADRAX = set(FEAT[12:23])
    jv = [i for i, m in enumerate(IG["mutation"]) if T3[ast.literal_eval(str(m))[0][3]] == EX_MT][0]
    Amu, Asg = IG[f"v{jv}_attr_mu"].astype(float), IG[f"v{jv}_attr_sig"].astype(float)
    row = w[(w.pos == SITE) & (w.mt == EX_MT)].iloc[0]
    ex = dict(exp=float(IG["true_ddg"][jv]), mu=float(IG["pred_mu"][jv]), sig=float(IG["intra_epistemic_std"][jv]),
              mu_csv=float(row.mu), sig_csv=float(row[U]), exp_csv=float(row.true_ddg),
              mu0=float(IG["f0_mut_mu"][jv]), dmu=float(IG["f_mut_mu"][jv] - IG["f0_mut_mu"][jv]),
              dls=float(IG["f_mut_epistemic"][jv] - IG["f0_mut_epistemic"][jv]),
              compl_err_mu=float(np.abs(IG["completeness_err_mut_mu"][jv])), compl_err_sig=float(np.abs(IG["completeness_err_mut_epistemic"][jv])))
    assert abs(ex["mu"] - ex["mu_csv"]) < 1e-4 and abs(ex["sig"] - ex["sig_csv"]) < 1e-4 and abs(ex["exp"] - ex["exp_csv"]) < 1e-4
    assert round(ex["mu"], 2) == 2.11 and round(ex["sig"], 2) == 0.47 and round(ex["exp"], 2) == 3.74
    nums["D"] = {k_: round(v_, 3) for k_, v_ in ex.items()}

    def top(A, key):
        fsum = A.sum(0); tp = list(np.argsort(-np.abs(fsum))[:6])
        vals = [fsum[i] for i in tp] + [fsum[[i for i in range(len(FEAT)) if i not in tp]].sum()]
        labs = [NICE.get(FEAT[i], FEAT[i]) for i in tp] + ["other features"]
        nums[key] = {l_: round(float(v_), 3) for l_, v_ in zip(labs, vals)}
        return labs, vals
    bars_mu, bars_sg = top(Amu, "D_mu_top"), top(Asg, "D_logsig_top")
    nums["D_madrax_terms_in_bars"] = sorted({l_ for k_ in ("D_mu_top", "D_logsig_top") for l_ in nums[k_]
                                             if any(NICE.get(f_, f_) == l_ for f_ in MADRAX)})
    return dict(mu=mat("mu"), sig=mat(U), cols=cols, wt_of=wt_of, ex=ex, bars_mu=bars_mu, bars_sg=bars_sg, nums=nums)


# ------------------------------------------------------------------------------------------------- components
STRUCT_IMG = None


def draw_structure(fig, slot, D, img_bottom=0.8, title_gap=1.0, **_):
    global STRUCT_IMG
    ax = canvas(fig, slot, "structure"); w, h = slot["w"], slot["h"]
    t1 = ax.text(w / 2, h, "Structure (2K5H)", ha="center", va="top", fontsize=FS_TITLE)
    t2 = ax.text(w / 2, h - 3.4, "mutated site L40 (red),\nresidues ≤ 9 Å (blue)", ha="center", va="top", fontsize=FS_LABEL,
                 color=GREY, linespacing=1.15)
    if STRUCT_IMG is None:
        im = mpimg.imread(render())
        m = im[..., :3].min(-1) < 0.97; ys, xs = np.where(m)
        STRUCT_IMG = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    im = STRUCT_IMG
    top = h - 3.4 - 2 * FS_LABEL * 1.15 * PT - title_gap               # below the subtitle
    hi = top - img_bottom; wi = hi * im.shape[1] / im.shape[0]
    if wi > w: wi = w; hi = wi * im.shape[0] / im.shape[1]
    ext = (w / 2 - wi / 2, w / 2 + wi / 2, img_bottom, img_bottom + hi)
    ax.imshow(im, extent=ext, zorder=1, interpolation="lanczos"); ax.set_xlim(0, w); ax.set_ylim(0, h)
    unclip(ax)
    return dict(ax=ax, image=ext, texts=[t1, t2])


def draw_pipeline(fig, slot, D, yc=22.0, rows=(35.0, 24.0, 13.0), **_):
    """WT/MT graphs -> concatenated feature matrix -> GATv2 (x 8 seeds) -> three heads -> evidential head -> (to outputs).
    rows = centre lines of the Global, Multi-mutation and Physics rows; the evidential head's three text lines sit on them."""
    ax = canvas(fig, slot, "pipeline"); w, h = slot["w"], slot["h"]; y1, y2, y3 = rows
    rng = np.random.default_rng(7); out = dict(ax=ax, arrows={}, boxes={}, texts={})
    L = ARROW_L
    # --- WT and MT graphs (same graph, different node features), fed from the structure at (0, yc)
    R = 4.0; GX = 4.0 + R; yW, yM = yc + 9.0, yc - 9.0
    for yv, fc, lab, va, dy in [(yW, "white", "WT features", "bottom", R + 0.6), (yM, MUT, "MT features", "top", -R - 0.6)]:
        mini_graph(ax, GX, yv, R, fc)
        out["texts"][lab] = ax.text(GX, yv + dy, lab, ha="center", va=va, fontsize=FS_LABEL, color=GREY)
    out["arrows"]["struct_WT"] = arrow(ax, (0, yc), (GX - R, yW)); out["arrows"]["struct_MT"] = arrow(ax, (0, yc), (GX - R, yM))
    sg = ax.text(GX, yc, "same\ngraph", ha="center", va="center", fontsize=FS_LABEL, color=GREY, style="italic", linespacing=1.05)
    ax.plot([GX, GX], [yM + R + 0.3, yc - 2.7], c=LGREY, lw=LW_THIN, ls=(0, (1.5, 1.5)))
    ax.plot([GX, GX], [yc + 2.7, yW - R - 0.3], c=LGREY, lw=LW_THIN, ls=(0, (1.5, 1.5)))
    out["texts"]["same graph"] = sg
    # --- concatenated node-feature matrix: rows = residues, columns = [x_WT || x_MT - x_WT]
    NR, NC, CW, CH = 9, 12, 1.70, 2.40
    MX = GX + R + L; MW, MH = NC * CW, NR * CH; MY = yc - MH / 2
    out["arrows"]["WT_mat"] = arrow(ax, (GX + R, yW), (MX, yW)); out["arrows"]["MT_mat"] = arrow(ax, (GX + R, yM), (MX, yM))
    M = rng.uniform(0.05, 0.75, (NR, NC)); M[:, NC // 2:] *= 0.35; M[4, NC // 2:] = rng.uniform(0.55, 1.0, NC // 2)
    out["boxes"]["matrix"] = heat_grid(ax, MX, MY, M, CW, CH)
    ax.plot([MX + MW / 2] * 2, [MY - 0.6, MY + MH + 0.6], c=INK, lw=LW_BOLD, zorder=6)
    ax.add_patch(Rectangle((MX - 0.25, MY + (NR - 1 - 4) * CH), MW + 0.5, CH, fc="none", ec=MUT, lw=LW_BOLD, zorder=7))
    out["texts"]["xwt"] = ax.text(MX + MW / 4, MY + MH + 0.9, r"$x_\mathrm{WT}$", ha="center", va="bottom", fontsize=FS_LABEL)
    out["texts"]["xmt"] = ax.text(MX + 3 * MW / 4, MY + MH + 0.9, r"$x_\mathrm{MT}-x_\mathrm{WT}$", ha="center", va="bottom", fontsize=FS_LABEL)
    out["texts"]["concat"] = ax.text(MX + MW / 2, MY + MH + 4.2, "Concatenate", ha="center", va="bottom", fontsize=FS_TITLE)
    out["texts"]["residues"] = ax.text(MX - 0.7, yc, "residues", rotation=90, ha="right", va="center", fontsize=FS_LABEL, color=GREY)
    out["texts"]["feat"] = ax.text(MX + MW / 2, MY - 1.0, "23 + 23 features\nper residue", ha="center", va="top", fontsize=FS_LABEL,
                                   color=GREY, linespacing=1.15)
    MR = MX + MW
    # --- GATv2 stack (4 layers), fed at the stack's left-edge midpoint
    LWd, OFF = 13.0, 1.0
    front = (y2 - 4.0, y1 + 4.0)                                    # front layer spans both rows it feeds
    G0 = MR + L
    stack_y = (front[0] - 3 * OFF, front[1]); yg = (stack_y[0] + stack_y[1]) / 2
    for k in range(4):
        rbox(ax, G0 + OFF * k, front[0] - OFF * (3 - k), LWd, front[1] - front[0], fc=BLUES(0.18 + 0.12 * k), z=2 + k)
    FX0 = G0 + 3 * OFF; FX1 = FX0 + LWd
    out["boxes"]["GAT_front"] = (FX0, front[0], LWd, front[1] - front[0])
    out["texts"]["GAT"] = ax.text((FX0 + FX1) / 2, (front[0] + front[1]) / 2, "GATv2\n4 layers", ha="center", va="center",
                                  fontsize=FS_LABEL, zorder=9, linespacing=1.15)
    out["arrows"]["mat_GAT"] = arrow(ax, (MR, yg), (G0, yg))
    out["texts"]["onepass"] = ax.text((FX0 + FX1) / 2 - 1.5, front[1] + 1.0, "one pass on the\nwild-type graph", ha="center",
                                      va="bottom", fontsize=FS_LABEL, color=GREY, linespacing=1.15)
    # --- heads: one column, one width, one height, centred on the three row lines
    HX, HW, HH = FX1 + L, 25.0, 8.0
    heads = [(y1, "Global head", "all residues + site", r"$\gamma_\mathrm{base}$"),
             (y2, "Multi-mutation head", "≥ 2 mutations only", r"$\gamma_\mathrm{epi}$"),
             (y3, "Physics prior", "linear in Σ ΔE (MadraX)", r"$\gamma_\mathrm{phys}$")]
    VX, VW = HX + HW + L, 12.0
    for y, t1, t2, g in heads:
        out["boxes"][t1] = rbox(ax, HX, y - HH / 2, HW, HH, ls=(0, (3, 1.5)) if "Multi" in t1 else "-")
        out["texts"][t1] = two_line(ax, HX + HW / 2, y, t1, t2)
        out["arrows"]["head_" + t1] = arrow(ax, (HX + HW, y), (VX, y))
        out["texts"]["g_" + t1] = ax.text(HX + HW + L / 2, y + 0.5, g, ha="center", va="bottom", fontsize=FS_LABEL)
    out["arrows"]["GAT_global"] = arrow(ax, (FX1, y1), (HX, y1)); out["arrows"]["GAT_multi"] = arrow(ax, (FX1, y2), (HX, y2))
    # MadraX energies bypass the encoder: one straight arrow from the matrix to the physics prior
    out["arrows"]["madrax"] = arrow(ax, (MR, y3), (HX, y3))
    out["texts"]["madrax"] = ax.text(((MR + G0) / 2 + HX) / 2, y3 - 0.6, "MadraX energies", ha="center", va="top",
                                     fontsize=FS_LABEL, color=GREY)
    # --- evidential head: spans the three rows; its three lines sit on the row lines
    out["boxes"]["evid"] = rbox(ax, VX, y3 - HH / 2, VW, y1 - y3 + HH, fc=BLUES(0.30))
    out["texts"]["evid"] = [ax.text(VX + VW / 2, y1, "Evidential\nhead", ha="center", va="center", fontsize=FS_LABEL, zorder=6, linespacing=1.1),
                            ax.text(VX + VW / 2, y2, r"$\mu = \Sigma\gamma$", ha="center", va="center", fontsize=FS_LABEL, zorder=6),
                            ax.text(VX + VW / 2, y3, r"$\nu, \alpha, \beta$", ha="center", va="center", fontsize=FS_LABEL, zorder=6)]
    ye = y3 - HH / 2 + (y1 - y3 + HH) / 2
    out["arrows"]["evid_out"] = arrow(ax, (VX + VW, ye), (w, ye))
    # --- ensemble region (x 8 seeds): GAT, heads and evidential head
    EX0, EX1 = (MR + G0) / 2, VX + VW + 1.6
    EY0, EY1 = 2.6, h - 0.4
    ax.add_patch(FancyBboxPatch((EX0, EY0), EX1 - EX0, EY1 - EY0, boxstyle="round,pad=0,rounding_size=1.5", fc=PANEL_BG,
                                ec=PANEL_EC, lw=LW, ls=DASH, zorder=0))
    out["texts"]["ens"] = ax.text(EX1 - 1.4, EY1 - 1.0, "× 8 models (seeds), averaged", ha="right", va="top", fontsize=FS_LABEL, color=GREY)
    out.update(rows=rows, yc=yc, ye=ye, x_out=w)
    unclip(ax)
    return out


def draw_outputs(fig, slot, D, ye=24.0, oy=21.0, peak=15.0, **_):
    """Predictive distribution, mu and sigma_e, with the two questions; a dashed stub carries the IG path down from it."""
    ax = canvas(fig, slot, "outputs"); w, h = slot["w"], slot["h"]
    cw = min(w - 2.0, 27.0); ox0, ox1 = w / 2 - cw / 2, w / 2 + cw / 2; xm = w / 2
    xx = np.linspace(-3.2, 3.2, 300); yy = np.exp(-xx ** 2 / 2)
    X = ox0 + (xx + 3.2) / 6.4 * cw; Y = oy + yy * peak; sd = cw / 6.4
    band = np.abs(xx) < 1
    ax.fill_between(X[band], oy, Y[band], color=BLUES(0.35), lw=0, zorder=2)
    ax.plot(X, Y, c=INK, lw=LW_BOLD, zorder=3); ax.plot([ox0, ox1], [oy, oy], c=INK, lw=LW)
    ax.plot([xm, xm], [oy, oy + peak], c=INK, lw=LW, ls=(0, (2.5, 1.5)), zorder=3)
    ax.annotate("", xy=(xm + sd, oy + 2.6), xytext=(xm, oy + 2.6), arrowprops=dict(arrowstyle="<->", lw=LW, color=BLUES(0.9),
                                                                                    shrinkA=0, shrinkB=0, mutation_scale=4), zorder=4)
    t_sig = ax.text(xm + sd / 2, oy + 3.1, r"$\sigma_e$", ha="center", va="bottom", fontsize=FS_LABEL, color=BLUES(0.95), zorder=5)
    t_mu = ax.text(xm, oy + peak + 0.8, r"$\mu$", ha="center", va="bottom", fontsize=FS_TITLE)
    t_f = ax.text(xm, oy - 1.0, r"$\sigma_e^2 = \langle \beta / \nu(\alpha-1) \rangle_\mathrm{seeds}$", ha="center", va="top", fontsize=FS_LABEL)
    t_q = ax.text(xm, oy - 5.6, r"$\mu$: how large is the effect?" + "\n" + r"$\sigma_e$: how far can it be trusted?",
                  ha="center", va="top", fontsize=FS_LABEL, linespacing=1.35)
    fig.canvas.draw(); bb = t_q.get_window_extent().transformed(ax.transData.inverted())
    stub = ax.plot([xm, xm], [0, bb.y0 - 1.2], c=GREY, lw=LW_BOLD, ls=DASH, zorder=1)[0]
    unclip(ax)
    return dict(ax=ax, xm=xm, texts=[t_mu, t_sig, t_f, t_q], curve=(ox0, ox1, oy), stub=stub)


def draw_ig(fig, slot, D, x_left=13.0, x_right=150.0, yb=3.2, **_):
    """The explanation path from the prediction back to the structure. Right leg at x_right (outputs' centre line), left leg at
    x_left (structure's centre line). Icons are centred on the dashed line; the three labels share one baseline above it;
    the three line segments between legs and icons have equal length, each with a direction mark at its midpoint."""
    ax = canvas(fig, slot, "ig"); w, h = slot["w"], slot["h"]; out = dict(ax=ax, yb=yb, icons={}, marks=[])
    # icon sizes
    SN, SCW, SCH = 12, 1.9, 2.8; strip_w = SN * SCW
    G = TEMPL["single"]; N = G["nodes"]; inn = [i for i, n_ in enumerate(N) if n_[0] != "white"]
    gs = 0.032; gx0, gy0, gx1, gy1 = template_extent("single", nodes_only=True); graph_w = (gx1 - gx0) * gs * 1.0
    seg = (x_right - x_left - strip_w - graph_w) / 3                 # three equal segments
    graph_c = x_left + seg + graph_w / 2; strip_c = graph_c + graph_w / 2 + seg + strip_w / 2
    lab_y = yb + 3.4
    # path
    ax.plot([x_right, x_right, x_left], [h, yb, yb], c=GREY, lw=LW_BOLD, ls=DASH, zorder=1)
    out["leg"] = arrow(ax, (x_left, yb), (x_left, h), c=GREY, ls=DASH, z=1)
    for xs in (x_left + seg / 2, graph_c + graph_w / 2 + seg / 2, strip_c + strip_w / 2 + seg / 2):
        out["marks"].append(ax.plot([xs], [yb], marker="<", ms=4, c=GREY, mec="none", zorder=2)[0])
    # integrated gradients label over the first segment
    ig_x = strip_c + strip_w / 2 + seg / 2
    out["t_ig"] = ax.text(ig_x, lab_y, "integrated gradients\nof μ and log $\\sigma_e$", ha="center", va="bottom", fontsize=FS_LABEL,
                          color=GREY, linespacing=1.15)
    # per feature (sum over residues): strip centred on the path
    fv = np.array([0.95, 0.30, 0.80, 0.15, 0.55, 0.10, 0.20, 0.45, 0.08, 0.35, 0.12, 0.25])
    ax.add_patch(Rectangle((strip_c - strip_w / 2 - 0.8, yb - SCH / 2 - 0.6), strip_w + 1.6, SCH + 1.2, fc="white", ec="none", zorder=2))
    out["icons"]["strip"] = heat_grid(ax, strip_c - strip_w / 2, yb - SCH / 2, fv[None, :], SCW, SCH, z=3)
    out["t_feat"] = ax.text(strip_c, lab_y, "per feature (Σ over residues)", ha="center", va="bottom", fontsize=FS_LABEL, color=GREY)
    # per residue (sum over features): the single-mutant template graph, centred on the path
    cx0, cy0 = (gx0 + gx1) / 2, (gy0 + gy1) / 2
    T = lambda i: (graph_c + (N[i][1] - cx0) * gs, yb - (N[i][2] - cy0) * gs)
    gh = (gy1 - gy0) * gs
    ax.add_patch(Rectangle((graph_c - graph_w / 2 - 0.8, yb - gh / 2 - 0.4), graph_w + 1.6, gh + 0.8, fc="white", ec="none", zorder=2))
    for a_, b_ in G["edges"]:
        if a_ in inn and b_ in inn: ax.plot(*zip(T(a_), T(b_)), c=INK, lw=LW, zorder=3)
    circ = []
    for k_, i in enumerate(inn):
        red = N[i][0] == "red"
        circ.append(ax.add_patch(Circle(T(i), NODE_PX * gs * (1.1 if red else 1.0), fc=BLUES([1.0, 0.55, 0.25, 0.75, 0.40][k_]),
                                        ec=MUT if red else EDGE, lw=LW_BOLD if red else LW, zorder=4)))
    out["icons"]["graph"] = circ
    out["t_res"] = ax.text(graph_c, lab_y, "per residue (Σ over features)", ha="center", va="bottom", fontsize=FS_LABEL, color=GREY)
    out.update(strip_c=strip_c, graph_c=graph_c, seg=seg)
    unclip(ax)
    return out


B_CASES = [("single", "Single mutant", "residues within 9 Å form the graph"),
           ("joint", "Double, nearby sites", "neighborhoods overlap: one graph"),
           ("disjoint", "Double, distant sites", "neighborhoods separate: two subgraphs")]


def draw_bcases(fig, slot, D, bw=36.0, bh=18.0, **_):
    """Three equal boxes and the legend block as four items with equal gaps: first box flush left, legend flush right.
    Labels centred under each box. One shared scale for the three graphs; each graph's extent is centred in its box."""
    ax = canvas(fig, slot, "bcases"); w, h = slot["w"], slot["h"]; out = dict(ax=ax, boxes=[], graphs=[], labels=[], legend=[])
    pad = 1.0
    s = min(min((bw - 2 * pad) / (e[2] - e[0]), (bh - 2 * pad) / (e[3] - e[1])) for e in map(template_extent, [c[0] for c in B_CASES]))
    # legend block: three rows (dot + label), left-aligned inside the block, block flush right and centred on the boxes
    items = [(MUT, MUT, "mutated residue"), (NODE, EDGE, "graph node"), ("white", LGREY, "outside 9 Å")]
    rows = [h - bh / 2 + 3.2, h - bh / 2, h - bh / 2 - 3.2]
    for (fc, ec, lab), y in zip(items, rows):
        c = ax.add_patch(Circle((0.9, y), 0.9, fc=fc, ec=ec, lw=LW)); t = ax.text(2.6, y, lab, va="center", ha="left", fontsize=FS_LABEL, color=GREY)
        out["legend"].append((c, t))
    fig.canvas.draw(); inv = ax.transData.inverted()
    leg_w = max(t.get_window_extent().transformed(inv).x1 for _, t in out["legend"])
    for c, t in out["legend"]:
        c.center = (c.center[0] + w - leg_w, c.center[1]); t.set_x(t.get_position()[0] + w - leg_w)
    gap = (w - 3 * bw - leg_w) / 3
    xs = [bw / 2 + k * (bw + gap) for k in range(3)]
    for (key, t1, t2), cx in zip(B_CASES, xs):
        out["boxes"].append(rbox(ax, cx - bw / 2, h - bh, bw, bh, fc="white", ec="#C9D6E6"))
        gw, gh = template_graph(ax, cx, h - bh / 2, key, s); out["graphs"].append((cx, h - bh / 2, gw, gh))
        a = ax.text(cx, h - bh - 1.2, t1, ha="center", va="top", fontsize=FS_TITLE)
        b = ax.text(cx, h - bh - 1.2 - FS_TITLE * 1.25 * PT, t2, ha="center", va="top", fontsize=FS_LABEL, color=GREY)
        out["labels"].append((a, b))
    out.update(scale=s, gap=gap, leg_w=leg_w)
    unclip(ax)
    return out


def draw_heatmaps(fig, slot, D, cell=1.62, hm_top_from_top=8.4, gap=3.0, hm_x0=5.2, cb_y=6.9, **_):
    ax = canvas(fig, slot, "heatmaps"); w, h = slot["w"], slot["h"]; out = dict(ax=ax, axes=[])
    out["title"] = ax.text(0, h, f"Prediction and uncertainty around L{SITE}", ha="left", va="top", fontsize=FS_TITLE)
    cols, wt_of = D["cols"], D["wt_of"]
    HW, HH = cell * len(cols), cell * len(AA)
    hy = h - hm_top_from_top - HH
    ddg_norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=4.0); sig_norm = Normalize(0.15, 1.0)
    ddg_cmap = plt.get_cmap("RdBu_r").copy(); ddg_cmap.set_bad("#EDEDED"); sc = SIG_CMAP.copy(); sc.set_bad("#EDEDED")
    c_site = cols.index(SITE)
    for j, (M, ttl, cmap, norm, lab, ticks, ext) in enumerate([
            (D["mu"], "μ", ddg_cmap, ddg_norm, r"μ (kcal mol$^{-1}$)", [-1, 0, 2, 4], "max"),
            (D["sig"], r"$\sigma_e$", sc, sig_norm, r"$\sigma_e$ (kcal mol$^{-1}$)", [0.2, 0.6, 1.0], "both")]):
        x0 = hm_x0 + j * (HW + gap)
        a = inset(fig, slot, x0, hy, HW, HH, f"hm{j}")
        a.imshow(M, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest", extent=(-0.5, len(cols) - 0.5, len(AA) - 0.5, -0.5))
        for c, r in enumerate(cols): a.plot(c, AA.index(wt_of[r]), "o", ms=1.4, c=INK, mec="none")
        for sp in a.spines.values(): sp.set_visible(True); sp.set_linewidth(LW)
        a.set_xticks(range(len(cols))); a.set_xticklabels([f"{wt_of[r]}{r}" for r in cols], rotation=90, fontsize=FS_SMALL)
        a.set_yticks(range(len(AA))); a.set_yticklabels(AA if j == 0 else [], fontsize=FS_SMALL)
        a.tick_params(length=1.5, width=LW_THIN, pad=1)
        a.set_title(ttl, fontsize=FS_LABEL, pad=7)
        a.plot(c_site, -1.0, "v", ms=3, c=MUT, clip_on=False, mec="none"); a.set_xlim(-0.5, len(cols) - 0.5); a.set_ylim(len(AA) - 0.5, -0.5)
        a.add_patch(Rectangle((c_site - 0.5, AA.index(EX_MT) - 0.5), 1, 1, fill=False, ec="black", lw=LW_BOLD, zorder=6))
        if j == 0: a.set_ylabel("Mutant", fontsize=FS_LABEL, labelpad=1.5)
        cax = inset(fig, slot, x0 + 1.0, cb_y, HW - 2.0, 1.4, f"cb{j}")
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=ticks, extend=ext, extendfrac=0.06)
        cb.outline.set_linewidth(LW_THIN); cax.tick_params(labelsize=FS_TICK, length=1.5, width=LW_THIN, pad=0.8)
        cb.set_label(lab, fontsize=FS_LABEL, labelpad=0.8)
        out["axes"] += [a, cax]
    out.update(hm_y=hy, hm_h=HH)
    return out


def draw_bars(fig, slot, D, ax_y=6.7, ax_top_from_top=8.4, ax_w=30.0, lab_w=19.5, gap2=10.0, **_):
    ax = canvas(fig, slot, "bars"); w, h = slot["w"], slot["h"]; out = dict(ax=ax, axes=[])
    ex = D["ex"]
    out["title"] = ax.text(0, h, f"Why L{SITE}{EX_MT}: what drives μ and $\\sigma_e$", ha="left", va="top", fontsize=FS_TITLE)
    ah = h - ax_top_from_top - ax_y
    x1 = lab_w; x2 = w - ax_w                                         # second axes flush right
    specs = [(x1, D["bars_mu"], "#B2182B", "#2166AC", f"μ = {ex['mu']:.2f} (measured {ex['exp']:.2f})", r"attribution (kcal mol$^{-1}$)"),
             (x2, D["bars_sg"], SIGMA, "#6F87A6", f"$\\sigma_e$ = {ex['sig']:.2f} (calibrated: {ex['sig'] * S_STAR:.2f})", r"attribution (log $\sigma_e$)")]
    for k, (xb, (labs, vals), pc, nc, ttl, unit) in enumerate(specs):
        b = inset(fig, slot, xb, ax_y, ax_w, ah, f"bar{k}"); y = np.arange(len(vals))[::-1]
        b.barh(y, vals, height=0.66, color=[pc if v > 0 else nc for v in vals], lw=0)
        b.axvline(0, c=INK, lw=LW)
        b.set_yticks(y); b.set_yticklabels(labs, fontsize=FS_LABEL); b.tick_params(axis="y", length=0, pad=2)
        b.tick_params(axis="x", labelsize=FS_TICK, length=1.5, width=LW_THIN, pad=1)
        b.xaxis.set_major_locator(mpl.ticker.MultipleLocator(1.0))
        lo, hi = min(0, min(vals)), max(0, max(vals)); padx = 0.34 * (hi - lo)
        b.set_xlim(lo - (padx if lo < 0 else 0.05 * (hi - lo)), hi + padx); b.set_ylim(-0.6, len(vals) - 0.4)
        for yy, v in zip(y, vals):
            b.text(v + (0.03 if v >= 0 else -0.03) * (hi - lo), yy, f"{v:+.2f}".replace("-", "\u2212"), va="center", ha="left" if v >= 0 else "right", fontsize=FS_TICK)
        for sp in ("left", "top", "right"): b.spines[sp].set_visible(False)
        b.spines["bottom"].set_linewidth(LW)
        b.set_xlabel(unit, fontsize=FS_LABEL, va="baseline"); b.xaxis.set_label_coords(0.5, -5.54 / ah, transform=b.transAxes)  # same baseline in both
        b.set_title(ttl, fontsize=FS_LABEL, pad=7)
        out["axes"].append(b)
    return out


COMPONENTS = {"structure": draw_structure, "pipeline": draw_pipeline, "outputs": draw_outputs, "ig": draw_ig,
              "bcases": draw_bcases, "heatmaps": draw_heatmaps, "bars": draw_bars}

# ------------------------------------------------------------------------------------------------- structure render
PYMOL = """
import itertools, sys, numpy as np
from pymol import cmd
pdb, npz, out = sys.argv[1:4]
SITE, OFFSET = 74, 34          # PDB L74 = sequence position 40 (PDB resi = position + 34); MegaScale construct resi 35-96
IG = np.load(npz, allow_pickle=True)
cmd.load(pdb, "p"); cmd.split_states("p"); cmd.delete("p"); cmd.set_name("p_0001", "base")
for o in cmd.get_names("objects"):
    if o != "base": cmd.delete(o)
cmd.remove("base and not resi 35-96"); cmd.remove("solvent or hydro")
nodes = [int(r) + OFFSET for r in IG["v0_res_id"]]
sel_nodes = "base and resi " + "+".join(map(str, nodes))
cmd.hide("everything"); cmd.show("cartoon")
for s, v in [("cartoon_fancy_helices", 1), ("cartoon_smooth_loops", 1), ("cartoon_oval_length", 1.2), ("cartoon_oval_width", 0.30),
             ("cartoon_rect_length", 1.3), ("cartoon_rect_width", 0.38), ("cartoon_loop_radius", 0.22), ("orthoscopic", 1),
             ("ray_shadows", 0), ("antialias", 2), ("ambient", 0.55), ("direct", 0.45), ("reflect", 0.12), ("specular", 0.08),
             ("light_count", 2), ("ray_trace_mode", 0), ("depth_cue", 1), ("fog_start", 0.55), ("ray_opaque_background", 1),
             ("stick_radius", 0.38), ("sphere_scale", 0.38), ("cartoon_side_chain_helper", 1)]:
    cmd.set(s, v)
cmd.set_color("cgrey", [0.86, 0.86, 0.86]); cmd.set_color("cnode", [0.29, 0.52, 0.75]); cmd.set_color("cmut", [0.84, 0.19, 0.23])
cmd.set_color("cnode_l", [0.74, 0.83, 0.93])
cmd.color("cgrey", "base"); cmd.set("cartoon_color", "cgrey", "base"); cmd.set("cartoon_color", "cnode_l", sel_nodes)
cmd.show("spheres", f"({sel_nodes}) and name CA and not resi {SITE}"); cmd.color("cnode", f"({sel_nodes}) and name CA")
cmd.show("sticks", f"base and resi {SITE} and not name N+C+O"); cmd.color("cmut", f"base and resi {SITE}")
cmd.bg_color("white")
# orient so that the L40 side chain (CA -> side-chain centroid, plus centroid -> CA of the protein) points at the viewer
xyz = lambda s: np.array(cmd.get_coords(s))
d = xyz(f"base and resi {SITE} and not name N+C+O+CA").mean(0) - xyz(f"base and resi {SITE} and name CA")[0]
d2 = xyz(f"base and resi {SITE} and name CA")[0] - xyz("base and name CA").mean(0)
d = d / np.linalg.norm(d) + d2 / np.linalg.norm(d2); d /= np.linalg.norm(d)
cmd.orient("base"); v0 = cmd.get_view(); best = None
for ay, ax_ in itertools.product(range(-180, 180, 6), range(-90, 91, 6)):
    cmd.set_view(v0); cmd.turn("y", ay); cmd.turn("x", ax_)
    z = (d @ np.array(cmd.get_view()[:9]).reshape(3, 3))[2]
    if best is None or z > best[0]: best = (z, ay, ax_)
cmd.set_view(v0); cmd.turn("y", best[1]); cmd.turn("x", best[2])
cmd.turn("x", -20); cmd.turn("z", 90); cmd.zoom("base", 1.5)     # tilt back 20 deg; L40 neighbourhood at the top
cmd.png(out, width=2400, height=2000, dpi=600, ray=1)
"""


def render():
    """Fig. 1A structure: PyMOL render of 2K5H model 1 into intermediate/renders/, or the copy in assets/."""
    out = INTER / "renders" / "2k5h_L74_r2.png"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            import pymol  # noqa: F401
            subprocess.run([sys.executable, "-c", PYMOL, str(REF_DIR / "pdb_checks" / "2k5h.pdb"),
                            str(INTER / "2k5h_pos40_ig.npz"), str(out)], check=True)
        except ImportError:
            print("PyMOL not installed: using assets/2k5h_L74_r2.png")
            shutil.copy(ASSETS / "2k5h_L74_r2.png", out)
    return out


# ------------------------------------------------------------------------------------------------- build
def main():
    lay = json.load(open(ASSETS / "fig1_layout.json"))
    W, H, C = lay["width"], lay["height"], lay["components"]
    D = load_data(ensemble("mega_test"))

    def params_for(name):     # IG legs on the structure's and the outputs' centre lines
        if name != "ig": return {}
        ig = C["ig"]
        return dict(x_left=C["structure"]["x"] + C["structure"]["w"] / 2 - ig["x"],
                    x_right=C["outputs"]["x"] + C["outputs"]["w"] / 2 - ig["x"])

    comp = PAPER / "Figure_1_components"; comp.mkdir(parents=True, exist_ok=True)
    for name, slot in C.items():
        f = plt.figure(figsize=(slot["w"] * MM, slot["h"] * MM))
        COMPONENTS[name](f, dict(slot, x=0.0, y=0.0), D, **params_for(name))
        f.savefig(comp / f"fig1_{name}.pdf", transparent=True)
        f.savefig(comp / f"fig1_{name}.png", dpi=600, transparent=True)
        plt.close(f)
    fig = plt.figure(figsize=(W * MM, H * MM))
    for name, slot in C.items():
        COMPONENTS[name](fig, slot, D, **params_for(name))
    for k, (x, y) in lay["letters"].items():
        fig.text(x / W, 1 - y / H, k, fontsize=FS_LETTER, fontweight="bold", ha="left", va="top")
    check_text(fig, "Figure_1")
    fig.savefig(PAPER / "Figure_1.pdf")
    fig.savefig(PAPER / "Figure_1.png", dpi=600)
    plt.close(fig)
    json.dump(D["nums"], open(INTER / "fig1_numbers.json", "w"), indent=1)
    try:
        from pptx import Presentation
        from pptx.util import Mm, Pt
        from pptx.dml.color import RGBColor
    except ImportError:
        print("python-pptx not installed: Figure_1.pptx not written"); return
    prs = Presentation(); prs.slide_width, prs.slide_height = Mm(W), Mm(H)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    for name, slot in C.items():
        s.shapes.add_picture(str(comp / f"fig1_{name}.png"), Mm(slot["x"]), Mm(slot["y"]), Mm(slot["w"]), Mm(slot["h"])).name = f"fig1_{name}"
    for k, (x, y) in lay["letters"].items():
        tb = s.shapes.add_textbox(Mm(x), Mm(y), Mm(5), Mm(4)); tb.name = f"letter_{k}"
        tf = tb.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0; tf.word_wrap = False
        r = tf.paragraphs[0].add_run(); r.text = k; r.font.size = Pt(FS_LETTER); r.font.bold = True; r.font.name = "Arial"
        r.font.color.rgb = RGBColor(0, 0, 0)
    prs.save(PAPER / "Figure_1.pptx")


if __name__ == "__main__":
    main()
