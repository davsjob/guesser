"""Fig. 1A structure render (needs pymol-open-source). Run from results/figures/ (run_all.sh does).
2K5H model 1, MegaScale construct (resi 35-96). Mutated site L74 (PDB) = sequence position 40 (PDB resi = position + 34).
Graph nodes = the model's own graph for the L40X variants (27 residues, v0_res_id in data/2k5h_pos40_ig.npz, written by
fig1_extract_ig.py). White background, ray-traced, light grey cartoon, node residues as blue CA spheres, L40 in red sticks.
The view is rotated so that the L40 side chain points at the viewer. Writes parts/2k5h_L74_r2.png (cropped by fig1_lib.py)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from figpaths import PDB_2K5H
import itertools, numpy as np
from pymol import cmd
SITE, OFFSET = 74, 34
IG = np.load("data/2k5h_pos40_ig.npz", allow_pickle=True)
cmd.load(PDB_2K5H, "p")
cmd.split_states("p"); cmd.delete("p"); cmd.set_name("p_0001", "base")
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
cmd.set_color("cgrey", [0.86, 0.86, 0.86]); cmd.set_color("cnode", [0.29, 0.52, 0.75])   # figure blue #4A84BF
cmd.set_color("cmut", [0.84, 0.19, 0.23])                                                  # figure red #D7303A
cmd.set_color("cnode_l", [0.74, 0.83, 0.93])                                               # light tint of the figure blue
cmd.color("cgrey", "base"); cmd.set("cartoon_color", "cgrey", "base"); cmd.set("cartoon_color", "cnode_l", sel_nodes)   # node residues: light blue cartoon + blue CA spheres
cmd.show("spheres", f"({sel_nodes}) and name CA and not resi {SITE}"); cmd.color("cnode", f"({sel_nodes}) and name CA")
cmd.show("sticks", f"base and resi {SITE} and not name N+C+O"); cmd.color("cmut", f"base and resi {SITE}")
cmd.bg_color("white")
# orient so that the L40 side chain (CA -> side-chain centroid, plus centroid -> CA of the protein) points at the viewer (+z)
xyz = lambda s: np.array(cmd.get_coords(s))
d = xyz(f"base and resi {SITE} and not name N+C+O+CA").mean(0) - xyz(f"base and resi {SITE} and name CA")[0]
d2 = xyz(f"base and resi {SITE} and name CA")[0] - xyz("base and name CA").mean(0)
d = d / np.linalg.norm(d) + d2 / np.linalg.norm(d2); d /= np.linalg.norm(d)
cmd.orient("base"); v0 = cmd.get_view()
best = None
for ay, ax_ in itertools.product(range(-180, 180, 6), range(-90, 91, 6)):
    cmd.set_view(v0); cmd.turn("y", ay); cmd.turn("x", ax_)
    R = np.array(cmd.get_view()[:9]).reshape(3, 3); z = (d @ R)[2]
    if best is None or z > best[0]: best = (z, ay, ax_)
cmd.set_view(v0); cmd.turn("y", best[1]); cmd.turn("x", best[2])
# tilt 20 degrees back so the sheet is seen in perspective rather than face-on, then a small in-plane roll for a wide crop
cmd.turn("x", -20)
cmd.turn("z", 90)                       # in-plane: put the L40 neighbourhood at the top, away from the arrows leaving the render
cmd.zoom("base", 1.5)
print("view search best z, turn y, turn x:", best)
cmd.png("parts/2k5h_L74_r2.png", width=2400, height=2000, dpi=600, ray=1)
