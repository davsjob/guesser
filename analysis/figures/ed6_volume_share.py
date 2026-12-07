"""Extended Data Fig. 6A support: share of the variance of the mu attributions per feature, with a 95% protein
bootstrap CI, for MegaScale test singles and doubles.
Estimator: share_f = cov(A_f, t) / var(t), with A = mutation IG of mu summed over residues (attr_mut_mu.npz F_tot) and
t = pred_mu - mu_null. This is variance_decomposition.csv var_share (deepdive_attribution_mechanisms.py) and
audits/verify_attribution_section/part_c_doubles_limits.py step 5. Bootstrap: proteins resampled with replacement,
B = 500, numpy default_rng(7), percentile 2.5/97.5.
Inputs: the attribution cache written by attribution/extract.py (results/cache/megascale_test/{attr_mut_mu.npz, variants.csv}).
Writes data/ed6_volume_share.json. Usage: python ed6_volume_share.py"""
import ast, json, os
import numpy as np, pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figpaths import CACHE, DATA, FEATURES as F
FI = {f: i for i, f in enumerate(F)}
v = pd.read_csv(CACHE + "megascale_test/variants.csv"); X = np.load(CACHE + "megascale_test/attr_mut_mu.npz")["F_tot"].astype(float)
assert X.shape == (len(v), len(F))
t_all = (v.pred_mu - v.mu_null).values
def shares(A, t):
    Ac, tc = A - A.mean(0), t - t.mean(); return (Ac * tc[:, None]).sum(0) / (tc * tc).sum()
out = {}
for k, nm in ((1, "singles"), (2, "doubles")):
    m = (v.n_mutated == k).values; A, t, u = X[m], t_all[m], v.pdb.values[m]
    pt = shares(A, t); uu = np.unique(u); by = {p: np.where(u == p)[0] for p in uu}; rng = np.random.default_rng(7); bs = []
    for _ in range(500):
        i = np.concatenate([by[p] for p in rng.choice(uu, len(uu))]); bs.append(shares(A[i], t[i]))
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    out[nm] = dict(n=int(m.sum()), n_proteins=len(uu), share={f: round(float(pt[j]), 4) for j, f in enumerate(F)},
                   ci_protein={f: [round(float(lo[j]), 4), round(float(hi[j]), 4)] for j, f in enumerate(F)})
json.dump(out, open(DATA + "ed6_volume_share.json", "w"), indent=1)
for nm in out: print(nm, out[nm]["n"], out[nm]["n_proteins"], "Volume", out[nm]["share"]["Volume"], out[nm]["ci_protein"]["Volume"])
