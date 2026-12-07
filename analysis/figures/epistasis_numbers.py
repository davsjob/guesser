"""Fig. 2C-D and Extended Data Fig. 1B numbers: learned vs measured non-additivity of MegaScale test doubles.
Reads attribution megascale_test/tables/epistasis_per_variant.csv (attribution/analyses.py) and writes
data/epistasis_fig_key_numbers.json (Spearman rho of E_calc vs E_exp overall and by Ca-Ca distance of the two sites, with
95% site-pair bootstrap CIs, B = 2000, seed 0) and data/epistasis_fig_per_protein_ranking.csv (per-protein Spearman rho of
the measured ddG with the full prediction and with the sum of the predicted singles).
Spearman = Pearson of ranks. Usage: python epistasis_numbers.py [<out_dir>]"""
import ast, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figpaths import A3, DATA
OUT = sys.argv[1] if len(sys.argv) > 1 else DATA
d = pd.read_csv(A3 + "megascale_test/tables/epistasis_per_variant.csv").dropna(subset=["E_exp", "E_pred"])
d["pair"] = [p + ":" + "-".join(f"{c}{n}" for c, n in sorted((c, n) for c, _, n, _ in ast.literal_eval(m))) for p, m in zip(d.pdb, d.mutation)]
BINS = ["< 6 Å", "6–9 Å", "> 9 Å"]
d["bin"] = pd.cut(d.d12, [0, 6, 9, np.inf], right=False, labels=BINS).astype(str)
rng = np.random.default_rng(0); B = 2000
def sp(a, b): return np.corrcoef(pd.Series(a).rank().values, pd.Series(b).rank().values)[0, 1]
def boot(g, fn):
    pairs = g.pair.unique(); idx = {p: np.where(g.pair.values == p)[0] for p in pairs}
    return list(np.nanpercentile([fn(g.iloc[np.concatenate([idx[p] for p in rng.choice(pairs, len(pairs))])]) for _ in range(B)], [2.5, 97.5]))
rho = lambda g: sp(g.E_exp, g.E_pred)
K = {"n": len(d), "rho_all": rho(d), "bins": {}}
for b in BINS:
    g = d[d.bin == b]; K["bins"][b] = dict(n=len(g), rho=rho(g), rho_ci=boot(g, rho))
full = lambda g: sp(g.true_ddg, g.pred_mu); addp = lambda g: sp(g.true_ddg, g.add_pred)
K["rank_full"], K["rank_add_pred"] = full(d), addp(d)
P = pd.DataFrame([dict(pdb=p.replace(".pdb", ""), n=len(g), full=full(g), addsum=addp(g)) for p, g in d.groupby("pdb")])
K["per_protein_full_gt_add"] = int((P.full > P.addsum).sum()); K["n_proteins"] = len(P)
P.round(4).to_csv(os.path.join(OUT, "epistasis_fig_per_protein_ranking.csv"), index=False)
json.dump(K, open(os.path.join(OUT, "epistasis_fig_key_numbers.json"), "w"), indent=1, default=float)
print({b: (round(v["rho"], 3), [round(x, 2) for x in v["rho_ci"]], v["n"]) for b, v in K["bins"].items()}, K["per_protein_full_gt_add"], K["n_proteins"], round(K["rank_full"], 3), round(K["rank_add_pred"], 3))
