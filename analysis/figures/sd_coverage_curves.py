"""Extended Data Fig. 3 input: adds the plain ensemble spread SD(gamma_s) (ddof 1, 8 seed means) to the binned
selective-prediction curves, with the same bins, coverage grid and keep rule as audits/binned_selective_prediction.py
(copied below), and re-derives the sigma_e curves as a check against that audit.
Usage: python sd_coverage_curves.py <pred_dir> <coverage_curves.csv> <out_csv>"""
import sys, glob, numpy as np, pandas as pd
PRED, CC, OUT = sys.argv[1:4]
COV = np.round(np.arange(0.10, 1.0001, 0.05), 2); EDGES = [-np.inf, -0.5, 0.5, 1.5, 3.0, np.inf]
def assign_bins(pred): return np.digitize(pred, EDGES[1:-1], right=True)
def merge_small(b, nmin=40):
    b = b.copy(); L = len(EDGES) - 1
    while True:
        counts = np.bincount(b, minlength=L); small = [i for i, c in enumerate(counts) if c < nmin]
        if not small or L == 1: return b
        i = small[0]; j = i - 1 if i == L - 1 else i + 1; lo, hi = min(i, j), max(i, j); b[b == hi] = lo; b[b > hi] -= 1; L -= 1
def keep_mask(score, c, groups=None):
    n = len(score); keep = np.zeros(n, bool)
    if groups is None: keep[np.argsort(score, kind="stable")[: int(np.ceil(c * n))]] = True; return keep
    for g in np.unique(groups):
        gi = np.where(groups == g)[0]; keep[gi[np.argsort(score[gi], kind="stable")[: int(np.ceil(c * len(gi)))]]] = True
    return keep
dfs = [pd.read_csv(f) for f in sorted(glob.glob(PRED + "/mega_test_predictions_S4*.csv"))]
dfs = [d[d.direction == "Forward"].reset_index(drop=True) for d in dfs]; assert len(dfs) == 8
M = lambda c: np.column_stack([d[c].values for d in dfs])
df = dfs[0][["pdb", "true_ddg", "num_muts"]].copy()
v = np.maximum(M("v"), 1e-6); a = np.maximum(M("alpha"), 1 + 1e-6); b = np.maximum(M("beta"), 1e-6); mu = M("pred_ddg")
df["pred"] = mu.mean(1); df["se"] = np.sqrt(np.mean(b / (v * (a - 1)), 1)); df["sd"] = mu.std(1, ddof=1); df["abserr"] = (df.pred - df.true_ddg).abs()
rows = []
for name, d in [("singles", df[df.num_muts == 1]), ("doubles", df[df.num_muts == 2])]:
    d = d.reset_index(drop=True); bins = merge_small(assign_bins(d.pred.values))
    for sc, col in [("sigma", "se"), ("sd", "sd")]:
        for mode, gr in [("global", None), ("within_bin", bins)]:
            for c in COV:
                s = d[keep_mask(d[col].values, c, gr)]
                rows.append(dict(set=name, rule=f"{sc}_{mode}", coverage=c, mae=s.abserr.mean(), pearson=np.corrcoef(s.pred, s.true_ddg)[0, 1]))
new = pd.DataFrame(rows); old = pd.read_csv(CC)
chk = new[new.rule.str.startswith("sigma")].merge(old, on=["set", "rule", "coverage"], suffixes=("", "_old"))
print("max |MAE - audit| for sigma:", float((chk.mae - chk.mae_old).abs().max()), "n", len(chk))
out = pd.concat([old, new[new.rule.str.startswith("sd")]], ignore_index=True); out.to_csv(OUT, index=False)
for s in ["singles", "doubles"]:
    for r in ["sigma_global", "sd_global", "sigma_within_bin", "sd_within_bin"]:
        g = out[(out.set == s) & (out.rule == r)].set_index("coverage")
        print(s, r, "MAE@50%", round(g.mae[0.5], 3), "MAE@20%", round(g.mae[0.2], 3), "r@50%", round(g.pearson[0.5], 3))
