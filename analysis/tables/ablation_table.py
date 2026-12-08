"""Supplementary Table S5 and Extended Data Fig. 2: component ablations.

Pearson r of mu vs measured ddG (Forward rows) per seed for the full model and each of the 12 ablations
(seeds 42-45; options in the README, "Reproducing the paper"), then mean and SD (ddof=1) over seeds, and the
change relative to the full model. The last column of Table S5 ("Fwd + rev") is mean(mu_fwd) + mean(mu_rev) on
SSYM, with mu_rev the prediction on the reverse structure (SSYM-Rev); a perfectly antisymmetric model gives 0.
Reads $GUESSER_DATA/ablations/<config>/<dataset>_predictions_S<seed>.csv.
Writes results/tables/ablation_per_seed.csv, ablation_table.csv (long; read by figures/ed_fig2_ablations.py)
and table_s5_ablations.csv (the layout of Table S5)."""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA, RESULTS  # noqa: E402

CONFIGS = {"full": "Full model", "singles_only": "Singles only", "madrax_only": "MadraX features only",
           "no_madrax": "No MadraX features", "no_physics": "No physics module", "no_epistasis": "No epistasis module",
           "edl_0.01": "EDL lambda = 0.01", "edl_0.1": "EDL lambda = 0.1", "edl_1.0": "EDL lambda = 1.0",
           "radius_7": "Radius 7 A", "radius_11": "Radius 11 A", "radius_13": "Radius 13 A", "radius_15": "Radius 15 A"}
SEEDS = (42, 43, 44, 45)
FILES = {"fireprot_hf": "FireProt-HF", "ssym": "SSYM", "ssym_rev": "SSYM-Rev", "s669": "S669", "ptmul_d": "PTMUL-D"}
SETS = ["MegaScale-S", "MegaScale-D", "FireProt-HF", "SSYM", "SSYM-Rev", "S669", "PTMUL-D"]
ABL = DATA / "ablations"
OUT = RESULTS / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def forward(cfg, ds, seed):
    f = ABL / cfg / f"{ds}_predictions_S{seed}.csv"
    if not f.exists():
        sys.exit(f"missing {f} (download the ablations folder of the data deposit)")
    d = pd.read_csv(f)
    return d[d.direction == "Forward"]


rows = []
for cfg in CONFIGS:
    for s in SEEDS:
        rec = {"config": cfg, "seed": s}
        m = forward(cfg, "mega_test", s)
        parts = {"MegaScale-S": m[m.num_muts == 1], "MegaScale-D": m[m.num_muts >= 2]}
        parts.update({name: forward(cfg, ds, s) for ds, name in FILES.items()})
        for name, x in parts.items():
            rec[name] = pearsonr(x.pred_ddg, x.true_ddg)[0]
            rec[f"n_{name}"] = len(x)
        rec["fwd_plus_rev"] = parts["SSYM"].pred_ddg.mean() + parts["SSYM-Rev"].pred_ddg.mean()
        rows.append(rec)
per = pd.DataFrame(rows)
per.to_csv(OUT / "ablation_per_seed.csv", index=False)

long = []
for c in CONFIGS:
    p = per[per.config == c]
    for s in SETS + ["fwd_plus_rev"]:
        long.append({"config": c, "label": CONFIGS[c], "set": s, "mean_r": p[s].mean(), "sd_r": p[s].std(ddof=1)})
tab = pd.DataFrame(long)
full = tab[tab.config == "full"].set_index("set").mean_r
tab["delta_vs_full"] = tab.mean_r - tab.set.map(full)
tab.to_csv(OUT / "ablation_table.csv", index=False)  # full precision: the figure rounds to 3 dp

# Table S5 layout: full model "mean +- SD", ablations "mean (delta)", last column fwd + rev
wide = []
for c in CONFIGS:
    t = tab[tab.config == c].set_index("set")
    row = {"Configuration": CONFIGS[c]}
    for s in SETS:
        row[s] = (f"{t.mean_r[s]:.3f} +- {t.sd_r[s]:.3f}" if c == "full"
                  else f"{t.mean_r[s]:.3f} ({t.delta_vs_full[s]:+.3f})")
    row["Fwd + rev"] = f"{t.mean_r['fwd_plus_rev']:+.2f}"
    wide.append(row)
pd.DataFrame(wide).to_csv(OUT / "table_s5_ablations.csv", index=False)
print(pd.DataFrame(wide).to_string(index=False))
