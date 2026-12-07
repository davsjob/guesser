"""Fig. 4A-B error bars: 95% protein-cluster bootstrap CIs of the wrong-selection rates (MegaScale-S and FireProt-HF singles,
8-seed ensemble, forward).
  neutral: predicted-neutral calls (|mu| < 0.5), the top 20% by margin 0.5 - |mu| (mu only) or by P(neutral); wrong if the
           measured ddG is not neutral (|ddG| >= 0.5).
  stab:    the 5 best predicted-stabilizing picks per protein (proteins with >= 10 variants), ranked by -mu or by P(ddG < 0);
           wrong if the measured ddG >= 0.5.
  P(.) uses a normal with sd = sigma_e x s* (s* = 1.708) or, for comparison, SD(gamma_s) x 3.33 (both fitted on MegaScale-val).
Bootstrap: proteins resampled with replacement, B = 1000, numpy default_rng(0), percentile 2.5/97.5. The point estimates
equal figure_selection_numbers.csv (fig_selection_data.py). Writes data/fig4_selection_bootstrap.csv.
Usage: python selection_bootstrap.py [<pred_dir> <out_dir>]"""
import glob, math, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figpaths import DATA, PRED
PRED, OUT = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else (PRED, DATA)
_erf = np.vectorize(math.erf)
Phi = lambda z: 0.5 * (1 + _erf(np.asarray(z) / math.sqrt(2)))
S_E, S_SD = 1.708, 3.33
def load(name):
    seeds = [pd.read_csv(f) for f in sorted(glob.glob(f"{PRED}/{name}_predictions_S*.csv"))]
    seeds = [d[d.direction == "Forward"].reset_index(drop=True) for d in seeds]; assert len(seeds) == 8
    b = seeds[0][["pdb", "mutation", "true_ddg", "num_muts"]].copy()
    st = lambda c: np.stack([s[c].values for s in seeds])
    v, a, be, mu = st("v"), np.maximum(st("alpha"), 1 + 1e-6), st("beta"), st("pred_ddg")
    b["mu"] = mu.mean(0); b["se"] = np.sqrt((be / (np.maximum(v, 1e-6) * (a - 1))).mean(0)); b["sd"] = mu.std(0, ddof=1)
    b["protein"] = b.pdb.str.replace(".pdb", "", regex=False); return b


cls = lambda y: np.where(y <= -0.5, 0, np.where(y >= 0.5, 2, 1))
def neutral_wrong(d, score, cov=0.2):
    x = d[cls(d.mu.values) == 1]; w = (cls(x.true_ddg.values) != 1).astype(float); s = score(x)
    o = np.lexsort((np.arange(len(s)), -s)); k = int(round(cov * len(s))); return w[o[:k]].mean()
def top5_destab(d, score, k=5):
    s = score(d); y = d.true_ddg.values; out = []
    for _, ix in d.groupby("protein").indices.items():
        if len(ix) < 2 * k: continue
        o = ix[np.lexsort((ix, -s[ix]))][:k]; out.append((y[o] >= 0.5).mean())
    return np.mean(out)
margin = lambda x: 0.5 - np.abs(x.mu.values) + 1e-9
def p_neutral(col, sc):
    return lambda x: Phi((0.5 - x.mu.values) / (sc * x[col].values)) - Phi((-0.5 - x.mu.values) / (sc * x[col].values)) + 1e-9 * margin(x)
p_stab = lambda col, sc: (lambda x: Phi(-x.mu.values / (sc * x[col].values)))


data = {n: load(f) for n, f in [("MS", "mega_test"), ("FP", "fireprot_hf")]}
s1 = data["MS"][data["MS"].num_muts == 1]; fp = data["FP"][data["FP"].num_muts == 1]
SELV = {nm: dict(neutral=[neutral_wrong(d, margin), neutral_wrong(d, p_neutral("sd", S_SD)), neutral_wrong(d, p_neutral("se", S_E))],
                 stab=[top5_destab(d, lambda x: -x.mu.values), top5_destab(d, p_stab("sd", S_SD)), top5_destab(d, p_stab("se", S_E))])
        for nm, d in [("MegaScale-S", s1), ("FireProt-HF", fp)]}
print({k: {kk: [round(100 * x, 1) for x in vv] for kk, vv in v.items()} for k, v in SELV.items()})
rng = np.random.default_rng(0); NB = 1000; CI = {}; rows = []
for nm, d in [("MegaScale-S", s1), ("FireProt-HF", fp)]:
    prots = d.protein.unique(); idx = d.groupby("protein").indices
    fns = dict(neutral=[margin, p_neutral("sd", S_SD), p_neutral("se", S_E)], stab=[lambda x: -x.mu.values, p_stab("sd", S_SD), p_stab("se", S_E)])
    for key, fl in fns.items():
        bs = []
        for _ in range(NB):
            pick = rng.choice(prots, len(prots)); parts = []
            for j, p in enumerate(pick):
                g = d.iloc[idx[p]].copy(); g["protein"] = f"{p}#{j}"; parts.append(g)
            bd = pd.concat(parts, ignore_index=True)
            bs.append([(neutral_wrong if key == "neutral" else top5_destab)(bd, f) for f in fl])
        bs = np.array(bs) * 100; lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        dlo, dhi = np.percentile(bs[:, 2] - bs[:, 1], [2.5, 97.5]); mlo, mhi = np.percentile(bs[:, 2] - bs[:, 0], [2.5, 97.5])
        CI[(nm, key)] = (lo, hi)
        for k, lab in enumerate(["mu_only", "SD_gamma_s", "sigma_e"]):
            rows.append(dict(set=nm, task=key, ranking=lab, pct_wrong=100 * SELV[nm][key][k], ci_lo=lo[k], ci_hi=hi[k]))
        rows.append(dict(set=nm, task=key, ranking="sigma_e_minus_SD", pct_wrong=100 * (SELV[nm][key][2] - SELV[nm][key][1]), ci_lo=dlo, ci_hi=dhi))
        rows.append(dict(set=nm, task=key, ranking="sigma_e_minus_mu", pct_wrong=100 * (SELV[nm][key][2] - SELV[nm][key][0]), ci_lo=mlo, ci_hi=mhi))
pd.DataFrame(rows).round(2).to_csv(os.path.join(OUT, "fig4_selection_bootstrap.csv"), index=False)
print(pd.DataFrame(rows).round(1).to_string())
