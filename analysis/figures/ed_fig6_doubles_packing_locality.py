"""Extended Data Fig. 6: packing in double mutants and locality of the environment attributions.
A  share of the variance of the mu attributions (mutation IG) per feature, singles vs doubles (deepdive_attribution_mechanisms/
   variance_decomposition.csv, family mut_mu); error bar: 95% protein-bootstrap CI for the doubles volume share, from
   data/ed6_volume_share.json (ed6_volume_share.py; same estimator as the bars, which this script checks).
B  environment attribution per node by distance shell from the mutated site (audits/verify_attribution_section/
   results_part_a.json step1_localisation), with the site / > 9 A ratio and its 95% CI.
Usage: python ed_fig6_doubles_packing_locality.py <out_dir>"""
import sys, json, numpy as np, pandas as pd
from ed_style import *
OUT = sys.argv[1]
vd = pd.read_csv(A3 + "deepdive_attribution_mechanisms/variance_decomposition.csv")
pa = json.load(open(AUD + "verify_attribution_section/results_part_a.json"))["step1_localisation"]
fig = plt.figure(figsize=(180 * MM, 72 * MM))
r3 = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.45, left=0.13, right=0.975, top=0.88, bottom=0.17)
axC = fig.add_subplot(r3[0]); F = ["Volume", "Hydrophobicity", "VdW Clashes", "Polar Solvation", "Cyclic", "Aromatic", "VdW Energy"]
lab = {"VdW Clashes": "Clashes", "Polar Solvation": "Polar solvation", "VdW Energy": "VdW energy"}
m = vd[vd.family == "mut_mu"].set_index(["subset", "feature"]).var_share; yy = np.arange(len(F)); h = 0.38
axC.barh(yy - h / 2, [m["singles", f] * 100 for f in F], h, color="#8DB4DC", label="singles")
axC.barh(yy + h / 2, [m["doubles", f] * 100 for f in F], h, color=PLUM, label="doubles")
VS = json.load(open(DATA + "ed6_volume_share.json"))
for sub in ("singles", "doubles"):   # bars (variance_decomposition.csv) and the recomputed shares must be the same estimate
    assert all(abs(m[sub, f] - VS[sub]["share"][f]) < 6e-4 for f in F), sub
pv, (cl, chh) = VS["doubles"]["share"]["Volume"] * 100, [c * 100 for c in VS["doubles"]["ci_protein"]["Volume"]]
axC.errorbar([pv], [0 + h / 2], xerr=[[pv - cl], [chh - pv]], fmt="none", ecolor="k", elinewidth=0.6, capsize=1.5)
print("doubles volume", round(pv, 1), [round(cl, 1), round(chh, 1)])
axC.set_yticks(yy, [lab.get(f, f) for f in F]); axC.set_ylim(len(F) - 0.5, -0.6); axC.set_xlim(0, 62); axC.grid(True, axis="x")
axC.set_xlabel("share of variance of μ attributions (%)"); axC.legend(loc="lower right", fontsize=6.2, title="error bar: 95% CI (doubles volume)", title_fontsize=5.6)
title(axC, "Doubles shift towards packing"); letter(fig, axC, "A", 0.75)
axD = fig.add_subplot(r3[1]); sh = pa["env_per_node_share"]; xs = np.arange(4)
axD.bar(xs, np.array(sh) * 100, 0.62, color=["#2B5C8F", "#6E95BF", "#A9C2DE", "#D6E2EF"], edgecolor="#2B5C8F", lw=0.5)
for x_, v in zip(xs, sh): axD.text(x_, v * 100 + 0.4, f"{v * 100:.1f}", ha="center", va="bottom", fontsize=6.2)
axD.set_xticks(xs, ["mutated\nsite", "0–6 Å", "6–9 Å", "> 9 Å"]); axD.set_ylim(0, 31); axD.grid(True, axis="y")
axD.set_ylabel("environment attribution\nper node (%)")
axD.text(0.98, 0.95, f"site vs > 9 Å:\n{pa['env_site_over_periphery']:.1f}× [{pa['ci'][0]:.1f}, {pa['ci'][1]:.1f}]", transform=axD.transAxes, ha="right", va="top", fontsize=6.2)
title(axD, "Attribution is local"); letter(fig, axD, "B", 0.6)
print({f: (round(m["singles", f] * 100, 1), round(m["doubles", f] * 100, 1)) for f in F}, [round(x * 100, 1) for x in sh], pa["env_site_over_periphery"], pa["ci"])
save(fig, OUT, "ed_fig6_doubles_packing_locality")
