"""Fig. 1: build every component, the composite and an editable PPTX from one layout spec (fig1_layout.json), then measure.

Usage: python fig1_build.py [mega_test_uq.csv]      (python-pptx is optional; without it the PPTX is skipped)
Inputs (results/figures/): data/mega_test_uq.csv (build_uq_cache.py), data/2k5h_pos40_ig.npz (fig1_extract_ig.py),
parts/2k5h_L74_r2.png (fig1_render_structure.py, or the copy in assets/ without PyMOL).
Writes
  fig1_components/<name>.pdf + .png (600 dpi, transparent; each file is exactly its slot size)
  fig1_overview.pdf + .png (600 dpi; matplotlib, every component drawn into its slot as vectors)
  fig1_overview.pptx (component PNGs as pictures at the same positions, panel letters as editable text boxes)
  data/fig1_numbers.json, data/fig1_measurements.json, and prints the measurement table."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig1_lib as L
import matplotlib.pyplot as plt

ROOT = L.ROOT
LAY = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig1_layout.json")))
CSV = sys.argv[1] if len(sys.argv) > 1 else L.DATA + "mega_test_uq.csv"
D = L.load_data(CSV)
W, H = LAY["width"], LAY["height"]; C = LAY["components"]
OUTC = ROOT + "/fig1_components"; os.makedirs(OUTC, exist_ok=True)


def params_for(name):
    """Cross-component geometry, all derived from the layout: IG legs on the structure's and the outputs' centre lines."""
    if name == "ig":
        ig = C["ig"]
        return dict(x_left=C["structure"]["x"] + C["structure"]["w"] / 2 - ig["x"],
                    x_right=C["outputs"]["x"] + C["outputs"]["w"] / 2 - ig["x"])
    return {}


def draw_all(fig, offset=True):
    res = {}
    for name, slot in C.items():
        res[name] = L.COMPONENTS[name](fig, slot, D, **params_for(name))
    return res


# ------------------------------------------------------------------------------ 1. component files
for name, slot in C.items():
    f = plt.figure(figsize=(slot["w"] * L.MM, slot["h"] * L.MM))
    loc = dict(slot, x=0.0, y=0.0)
    L.COMPONENTS[name](f, loc, D, **params_for(name))
    f.savefig(f"{OUTC}/fig1_{name}.pdf", transparent=True)
    f.savefig(f"{OUTC}/fig1_{name}.png", dpi=600, transparent=True)
    plt.close(f)

# ------------------------------------------------------------------------------ 2. composite
fig = plt.figure(figsize=(W * L.MM, H * L.MM))
R = draw_all(fig)
letters = {k: fig.text(x / W, 1 - y / H, k, fontsize=L.FS_LETTER, fontweight="bold", ha="left", va="top") for k, (x, y) in LAY["letters"].items()}
import ncs_check; ncs_check.check(fig, "fig1_overview")
fig.savefig(ROOT + "/fig1_overview.pdf")
fig.savefig(ROOT + "/fig1_overview.png", dpi=600)
json.dump(D["nums"], open(ROOT + "/data/fig1_numbers.json", "w"), indent=1)

# ------------------------------------------------------------------------------ 3. measure (renderer bounding boxes, mm from top-left)
fig.canvas.draw(); rend = fig.canvas.get_renderer(); px = 25.4 / fig.dpi


def mm(bb):                                       # display bbox -> (x0, y0_top, x1, y1_bottom) in mm from top-left
    return np.array([bb.x0 * px, H - bb.y1 * px, bb.x1 * px, H - bb.y0 * px])


def union(bbs):
    a = np.array(bbs); return np.array([a[:, 0].min(), a[:, 1].min(), a[:, 2].max(), a[:, 3].max()])


def comp_bb(name):
    axs = [a for a in fig.axes if a.get_label() == name or a in R[name].get("axes", [])]
    bbs = []
    for a in axs:
        if a.get_label() == name:                 # canvas (axis off): union of its drawn children, not the axes box
            skip = {a.patch, a.xaxis, a.yaxis, a.title, a._left_title, a._right_title, *a.spines.values()}
            for c in a.get_children():
                if c in skip or not c.get_visible(): continue
                b = c.get_tightbbox(rend)
                if b is not None and b.width > 0 and np.isfinite(b.width): bbs.append(mm(b))
        else:
            b = a.get_tightbbox(rend)
            if b is not None: bbs.append(mm(b))
    return union(bbs)


def tbb(artist): return mm(artist.get_window_extent(rend))


def data2mm(ax, x, y):
    d = ax.transData.transform((x, y)); return d[0] * px, H - d[1] * px


BB = {n: comp_bb(n) for n in C}
LB = {k: tbb(t) for k, t in letters.items()}
allbb = union(list(BB.values()) + list(LB.values()))
M = {}
M["margins_mm"] = dict(left=allbb[0], right=W - allbb[2], top=allbb[1], bottom=H - allbb[3])
M["margin_LR_diff"] = abs(M["margins_mm"]["left"] - M["margins_mm"]["right"])
M["margin_TB_diff"] = abs(M["margins_mm"]["top"] - M["margins_mm"]["bottom"])
M["margin_all_spread"] = max(M["margins_mm"].values()) - min(M["margins_mm"].values())
gA = union([BB[n] for n in ("structure", "pipeline", "outputs", "ig")] + [LB["A"]])
gB = union([BB["bcases"], LB["B"]])
gC = union([BB["heatmaps"], LB["C"]]); gD = union([BB["bars"], LB["D"]])
gCD = union([gC, gD])
M["gutters_mm"] = {"A|B (vertical)": gB[1] - gA[3], "B|C,D (vertical)": gCD[1] - gB[3], "C|D (horizontal)": LB["D"][0] - BB["heatmaps"][2]}
M["gutter_spread"] = max(M["gutters_mm"].values()) - min(M["gutters_mm"].values())
M["letters_mm"] = {k: dict(x=float(v[0]), y=float(v[1])) for k, v in LB.items()}
M["letter_x_spread_ABC"] = max(LB[k][0] for k in "ABC") - min(LB[k][0] for k in "ABC")
M["letter_y_diff_CD"] = abs(LB["C"][1] - LB["D"][1])
M["letter_top_vs_panel_top"] = {"A": LB["A"][1] - gA[1], "B": LB["B"][1] - BB["bcases"][1], "C": LB["C"][1] - BB["heatmaps"][1], "D": LB["D"][1] - BB["bars"][1]}
M["letter_left_vs_margin"] = {k: LB[k][0] - allbb[0] for k in "ABC"}
M["component_overflow_mm"] = {n: float(max(C[n]["x"] - BB[n][0], C[n]["y"] - BB[n][1], BB[n][2] - (C[n]["x"] + C[n]["w"]), BB[n][3] - (C[n]["y"] + C[n]["h"]), 0)) for n in C}

# pipeline centre lines
P = R["pipeline"]; ax = P["ax"]; dev = {}
heads = ["Global head", "Multi-mutation head", "Physics prior"]
for row, hd in zip(P["rows"], heads):
    _, yrow = data2mm(ax, 0, row)
    hb = tbb(P["boxes"][hd]); ht = union([tbb(t) for t in P["texts"][hd]])
    items = {"head box centre": (hb[1] + hb[3]) / 2, "head text centre": (ht[1] + ht[3]) / 2,
             "arrow head->evid": data2mm(ax, *P["arrows"]["head_" + hd]["p0"])[1]}
    ev = P["texts"]["evid"][heads.index(hd)]; eb = tbb(ev); items["evidential text centre"] = (eb[1] + eb[3]) / 2
    if hd != "Physics prior": items["arrow GAT->head"] = data2mm(ax, *P["arrows"]["GAT_" + ("global" if hd == "Global head" else "multi")]["p1"])[1]
    else: items["arrow MadraX->prior"] = data2mm(ax, *P["arrows"]["madrax"]["p1"])[1]
    dev[hd] = {k: round(abs(v - yrow), 3) for k, v in items.items()}
hbs = [tbb(P["boxes"][hd]) for hd in heads]
dev["heads: centre-x spread"] = round(float(np.ptp([(b[0] + b[2]) / 2 for b in hbs])), 3)
dev["heads: height spread"] = round(float(np.ptp([b[3] - b[1] for b in hbs])), 3)
dev["heads: text-in-box x offset (max)"] = round(max(abs((union([tbb(t) for t in P["texts"][hd]])[0] + union([tbb(t) for t in P["texts"][hd]])[2]) / 2 - (b[0] + b[2]) / 2) for hd, b in zip(heads, hbs)), 3)
evb = tbb(P["boxes"]["evid"]); dev["evid box centre vs output arrow y"] = round(abs((evb[1] + evb[3]) / 2 - data2mm(ax, *P["arrows"]["evid_out"]["p0"])[1]), 3)
gf = P["boxes"]["GAT_front"]; gt = tbb(P["texts"]["GAT"]); gc = data2mm(ax, gf[0] + gf[2] / 2, gf[1] + gf[3] / 2)
dev["GAT text vs front layer centre"] = round(float(np.hypot((gt[0] + gt[2]) / 2 - gc[0], (gt[1] + gt[3]) / 2 - gc[1])), 3)
mb = tbb(P["boxes"]["matrix"]); dev["WT/MT arrows symmetric about matrix centre"] = round(abs((data2mm(ax, *P["arrows"]["WT_mat"]["p1"])[1] + data2mm(ax, *P["arrows"]["MT_mat"]["p1"])[1]) / 2 - (mb[1] + mb[3]) / 2), 3)
short = {k: round(a["L"], 3) for k, a in P["arrows"].items() if k not in ("madrax", "struct_WT", "struct_MT")}
dev["short arrow lengths (mm)"] = short; dev["short arrow length spread"] = round(float(np.ptp(list(short.values()))), 3)
dev["structure->WT / ->MT length diff"] = round(abs(P["arrows"]["struct_WT"]["L"] - P["arrows"]["struct_MT"]["L"]), 3)
M["pipeline_centre_line_dev_mm"] = dev

# outputs, IG
O = R["outputs"]; I = R["ig"]
xs_struct = data2mm(R["structure"]["ax"], (R["structure"]["image"][0] + R["structure"]["image"][1]) / 2, 0)[0]
xm_out = data2mm(O["ax"], O["xm"], 0)[0]
ig = {}
ig["left leg vs structure image centre x"] = abs(data2mm(I["ax"], params_for("ig")["x_left"], 0)[0] - xs_struct)
ig["right leg vs outputs centre x"] = abs(data2mm(I["ax"], params_for("ig")["x_right"], 0)[0] - xm_out)
_, ypath = data2mm(I["ax"], 0, I["yb"])
sb = tbb(I["icons"]["strip"]); gb = union([tbb(c) for c in I["icons"]["graph"]])
ig["strip centre y vs path"] = abs((sb[1] + sb[3]) / 2 - ypath)
ig["graph icon centre y vs path"] = abs((gb[1] + gb[3]) / 2 - ypath)
labs = [tbb(I[k]) for k in ("t_ig", "t_feat", "t_res")]
ig["label bottoms spread"] = float(np.ptp([b[3] for b in labs]))
ig["strip label centre x vs strip"] = abs((labs[1][0] + labs[1][2]) / 2 - (sb[0] + sb[2]) / 2)
ig["graph label centre x vs graph"] = abs((labs[2][0] + labs[2][2]) / 2 - (gb[0] + gb[2]) / 2)
segs = [gb[0] - data2mm(I["ax"], params_for("ig")["x_left"], 0)[0], sb[0] - gb[2], data2mm(I["ax"], params_for("ig")["x_right"], 0)[0] - sb[2]]
ig["path segments (mm)"] = [round(s, 2) for s in segs]
ig["path segment spread"] = float(np.ptp(segs))
ob = union([tbb(t) for t in O["texts"]]); ig["outputs text block centre x vs curve centre"] = abs((ob[0] + ob[2]) / 2 - xm_out)
M["ig_outputs_dev_mm"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ig.items()}

# B
Bc = R["bcases"]; bb_ = [tbb(b) for b in Bc["boxes"]]
b = {}
b["box width spread"] = float(np.ptp([x[2] - x[0] for x in bb_])); b["box height spread"] = float(np.ptp([x[3] - x[1] for x in bb_]))
b["box top spread"] = float(np.ptp([x[1] for x in bb_]))
gaps = [bb_[1][0] - bb_[0][2], bb_[2][0] - bb_[1][2]]; b["gaps (mm)"] = [round(g, 2) for g in gaps]; b["gap diff"] = abs(gaps[0] - gaps[1])
b["label centre x vs box centre (max)"] = max(abs((tbb(t)[0] + tbb(t)[2]) / 2 - (x[0] + x[2]) / 2) for (t1, t2), x in zip(Bc["labels"], bb_) for t in (t1, t2))
b["graph centre vs box centre (max)"] = max(float(np.hypot(*(np.array(data2mm(Bc["ax"], g[0], g[1])) - np.array([(x[0] + x[2]) / 2, (x[1] + x[3]) / 2])))) for g, x in zip(Bc["graphs"], bb_))
leg = union([union([tbb(c), tbb(t)]) for c, t in Bc["legend"]])
gaps.append(leg[0] - bb_[2][2]); b["gaps (mm)"] = [round(g, 2) for g in gaps]; b["gap spread (boxes + legend)"] = float(np.ptp(gaps))
b["legend block centre y vs box centre y"] = abs((leg[1] + leg[3]) / 2 - (bb_[0][1] + bb_[0][3]) / 2)
b["legend right vs B right"] = abs(leg[2] - (C["bcases"]["x"] + C["bcases"]["w"]))
M["B_dev_mm"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in b.items()}

# C/D shared lines
hm = mm(R["heatmaps"]["axes"][0].get_window_extent(rend)); br = mm(R["bars"]["axes"][0].get_window_extent(rend))
cd = {"heatmap top vs bar-axes top": abs(hm[1] - br[1]), "C ink bottom vs D ink bottom": abs(BB["heatmaps"][3] - BB["bars"][3]),
      "C title top vs D title top": abs(tbb(R["heatmaps"]["title"])[1] - tbb(R["bars"]["title"])[1])}
M["CD_dev_mm"] = {k: round(float(v), 3) for k, v in cd.items()}
M["component_ink_bbox_mm"] = {n: [round(float(v), 2) for v in bb] for n, bb in BB.items()}


def tolist(o):
    if isinstance(o, dict): return {k: tolist(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [tolist(v) for v in o]
    if isinstance(o, (np.floating, float)): return round(float(o), 3)
    return o


M = tolist(M)
json.dump(M, open(ROOT + "/data/fig1_measurements.json", "w"), indent=1)
print(json.dumps(M, indent=1, ensure_ascii=False))

# raster cross-check of the outer margins (non-white pixels of the 600 dpi PNG)
import matplotlib.image as mpimg
im = mpimg.imread(ROOT + "/fig1_overview.png"); ink = (im[..., :3].min(-1) < 0.98) & (im[..., 3] > 0.02 if im.shape[-1] == 4 else True)
ys, xs = np.where(ink); p = 25.4 / 600
print("raster margins mm: left %.2f right %.2f top %.2f bottom %.2f" % (xs.min() * p, (im.shape[1] - 1 - xs.max()) * p, ys.min() * p, (im.shape[0] - 1 - ys.max()) * p))

# ------------------------------------------------------------------------------ 4. PPTX
try:
    from pptx import Presentation
    from pptx.util import Mm, Pt
    from pptx.dml.color import RGBColor
    prs = Presentation(); prs.slide_width, prs.slide_height = Mm(W), Mm(H)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    for name, slot in C.items():
        s.shapes.add_picture(f"{OUTC}/fig1_{name}.png", Mm(slot["x"]), Mm(slot["y"]), Mm(slot["w"]), Mm(slot["h"])).name = f"fig1_{name}"
    for k, (x, y) in LAY["letters"].items():
        tb = s.shapes.add_textbox(Mm(x), Mm(y), Mm(5), Mm(4)); tb.name = f"letter_{k}"
        tf = tb.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0; tf.word_wrap = False
        r = tf.paragraphs[0].add_run(); r.text = k; r.font.size = Pt(L.FS_LETTER); r.font.bold = True; r.font.name = "Arial"
        r.font.color.rgb = RGBColor(0, 0, 0)
    prs.save(ROOT + "/fig1_overview.pptx"); print("pptx written")
except ImportError:
    print("python-pptx not importable: fig1_overview.pptx not written")
