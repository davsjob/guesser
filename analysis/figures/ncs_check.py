"""Text-overlap and clipping check at final physical size.
check(fig, name, bbox=None) draws the figure, records every text that is actually drawn (tick labels, labels, titles,
legend entries, annotations, value labels), and reports:
  overlaps  pairs of drawn texts whose boxes intersect by more than TOL mm in both x and y
  clipped   drawn texts that extend beyond the saved area (the figure, or bbox in inches when saved with a tight box)
Results go to data/overlap_report.json under the figure name. A text box is the layout box matplotlib reports
(ascender to descender), shrunk by TOL on each side, so lines that only touch are not counted. Rotated texts (e.g. 45 deg
tick labels) are tested as rotated rectangles (separating-axis test), since their axis-aligned boxes overlap by construction."""
import json, os
import numpy as np
import matplotlib.text as mtext
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figpaths import ROOT  # noqa: E402
TOL = 0.15                                                         # mm


def check(fig, name, bbox_inches=None):
    drawn = []; orig = mtext.Text.draw

    def rec(self, renderer):
        orig(self, renderer)
        if self.get_visible() and self.get_text().strip() and (self.get_alpha() is None or self.get_alpha() > 0):
            try: drawn.append((self, self.get_window_extent(renderer)))
            except Exception: pass
    mtext.Text.draw = rec
    try: fig.canvas.draw()
    finally: mtext.Text.draw = orig
    px = 25.4 / fig.dpi
    W, H = fig.get_size_inches() * 25.4
    if bbox_inches is not None:
        x0, y0, x1, y1 = bbox_inches.x0 * 25.4, bbox_inches.y0 * 25.4, bbox_inches.x1 * 25.4, bbox_inches.y1 * 25.4
    else: x0, y0, x1, y1 = 0, 0, W, H
    boxes, polys = [], []
    r = fig.canvas.get_renderer()
    for t, b in drawn:
        boxes.append((t.get_text().replace("\n", " ")[:40], b.x0 * px + TOL, b.y0 * px + TOL, b.x1 * px - TOL, b.y1 * px - TOL))
        ang = t.get_rotation() % 180
        if ang in (0, 90): polys.append(None); continue
        rot = t.get_rotation(); t.set_rotation(0); u = t.get_window_extent(r); t.set_rotation(rot)
        w, h = u.width * px / 2 - TOL, u.height * px / 2 - TOL; c = np.array([(b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2]) * px
        th = np.deg2rad(rot); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        polys.append(c + (R @ np.array([[-w, -h], [w, -h], [w, h], [-w, h]]).T).T)
    def poly(k):
        if polys[k] is not None: return polys[k]
        _, a, b_, c_, d = boxes[k]; return np.array([[a, b_], [c_, b_], [c_, d], [a, d]])
    def sat(P, Q):                                              # convex polygons overlap with positive area?
        for G in (P, Q):
            for k in range(4):
                e = G[(k + 1) % 4] - G[k]; n = np.array([-e[1], e[0]])
                p, q = P @ n, Q @ n
                if min(p.max(), q.max()) - max(p.min(), q.min()) <= 0: return False
        return True
    ov = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if min(a[3], b[3]) - max(a[1], b[1]) > 0 and min(a[4], b[4]) - max(a[2], b[2]) > 0 and a[0] and b[0]:
                if (polys[i] is None and polys[j] is None) or sat(poly(i), poly(j)): ov.append([a[0], b[0]])
    cl = [b[0] for b in boxes if b[1] < x0 - 1e-6 or b[3] > x1 + 1e-6 or b[2] < y0 - 1e-6 or b[4] > y1 + 1e-6]
    rep = dict(size_mm=[round(x1 - x0, 1), round(y1 - y0, 1)], n_texts=len(boxes), n_overlaps=len(ov), overlaps=ov, n_clipped=len(cl), clipped=cl)
    p = ROOT + "/data/overlap_report.json"
    allr = json.load(open(p)) if os.path.exists(p) else {}
    allr[name] = rep; json.dump(allr, open(p, "w"), indent=1, ensure_ascii=False)
    print(f"[check] {name}: {rep['size_mm'][0]} x {rep['size_mm'][1]} mm, {len(boxes)} texts, {len(ov)} overlaps, {len(cl)} clipped")
    for o in ov: print("   overlap:", o)
    for c in cl: print("   clipped:", c)
    return rep


def save_exact(fig, out_base, name, dpi=600):
    """Save at the figure's own size (no tight crop), after the check."""
    check(fig, name)
    for ext in ("pdf", "png"): fig.savefig(f"{out_base}.{ext}", dpi=dpi)
