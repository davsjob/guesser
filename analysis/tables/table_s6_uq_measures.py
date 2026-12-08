"""Supplementary Table S6: error ranking, calibration and within-bin filtering across benchmarks.

Eight-member ensemble, Forward rows. Per variant (s = seed):
  sigma_a = sqrt(mean_s beta/(alpha-1))          aleatoric
  sigma_e = sqrt(mean_s beta/(nu(alpha-1)))      epistemic (the paper's sigma_e)
  inv_phi = mean_s 1/(2 nu + alpha)              inverse total evidence 1/Phi
Columns:
  AUCO     area between the error-retention curve of the measure and the oracle, over random minus oracle
           (0 = oracle, 1 = random; same function as audits/uq_measures_benchmarks.py)
  rho      Spearman correlation of the measure with |error|
  ENCE     on s* sigma_e (s* = 1.708, fitted on MegaScale-val singles) across deciles of sigma_e
  r_50%    Pearson r after keeping the 50% lowest-sigma_e predictions within each predicted-ddG bin
           (bins <=-0.5 | -0.5..0.5 | 0.5..1.5 | 1.5..3 | >3 kcal/mol; bins with < 40 variants merged into a neighbour)
Also: 95% protein-bootstrap CIs (B = 1000) of r_50% - r_full and of AUCO(sigma_e) - AUCO(1/Phi).
Writes results/tables/table_s6_uq_measures.csv. Usage: python table_s6_uq_measures.py [B]"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
_trapz = getattr(np, "trapezoid", None) or np.trapz  # np.trapz is deprecated in NumPy 2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import PRED, RESULTS  # noqa: E402

S_STAR = 1.708
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
OUT = RESULTS / "tables"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
MEAS = ["sigma_a", "sigma_e", "inv_phi"]


def load(ds):
    fs = sorted(glob.glob(PRED + f"{ds}_predictions_S4*.csv"))
    assert len(fs) == 8, (ds, len(fs))
    dfs = [pd.read_csv(f) for f in fs]
    dfs = [d[d.direction == "Forward"].reset_index(drop=True) for d in dfs]
    o = dfs[0][["pdb", "mutation", "true_ddg", "num_muts"]].copy()
    for d in dfs[1:]:
        assert (d.mutation.values == o.mutation.values).all() and (d.pdb.values == o.pdb.values).all()
    M = lambda c: np.column_stack([d[c].values for d in dfs])  # noqa: E731
    v, a, b = M("v").clip(1e-6), M("alpha").clip(1 + 1e-6), M("beta").clip(1e-6)
    o["mu"] = M("pred_ddg").mean(1)
    o["abs_err"] = (o.mu - o.true_ddg).abs()
    o["sigma_a"] = np.sqrt((b / (a - 1)).mean(1))
    o["sigma_e"] = np.sqrt((b / (v * (a - 1))).mean(1))
    o["inv_phi"] = (1 / (2 * v + a)).mean(1)
    return o


def curve(order, e, fr):
    n = len(e)
    return np.array([e[order[: max(1, int(round(f * n)))]].mean() for f in fr])


def auco(s, e):
    fr = np.linspace(1, 0.05, 20)
    c, o, r = curve(np.argsort(s), e, fr), curve(np.argsort(e), e, fr), np.full_like(fr, e.mean())
    return _trapz(c - o, fr[::-1]) / _trapz(r - o, fr[::-1])


def ence(d):
    s, e = S_STAR * d.sigma_e.values, (d.mu - d.true_ddg).values
    q = pd.qcut(s, 10, labels=False, duplicates="drop")
    rmv = np.array([np.sqrt(np.mean(s[q == k] ** 2)) for k in range(q.max() + 1)])
    rmse = np.array([np.sqrt(np.mean(e[q == k] ** 2)) for k in range(q.max() + 1)])
    return float(np.mean(np.abs(rmv - rmse) / rmv))


EDGES = [-np.inf, -0.5, 0.5, 1.5, 3.0, np.inf]


def bins(pred, nmin=40):
    b = np.digitize(pred, EDGES[1:-1], right=True); L = len(EDGES) - 1
    while True:
        cnt = np.bincount(b, minlength=L); small = [i for i, c in enumerate(cnt) if c < nmin]
        if not small or L == 1:
            return b
        i = small[0]; j = i - 1 if i == L - 1 else i + 1; lo, hi = min(i, j), max(i, j)
        b[b == hi] = lo; b[b > hi] -= 1; L -= 1


def keep_within(score, g, c=0.5):
    k = np.zeros(len(score), bool)
    for q in np.unique(g):
        gi = np.where(g == q)[0]
        k[gi[np.argsort(score[gi], kind="stable")[: int(np.ceil(c * len(gi)))]]] = True
    return k


def r_within(d):
    k = keep_within(d.sigma_e.values, bins(d.mu.values))
    r = lambda m: np.corrcoef(d.mu.values[m], d.true_ddg.values[m])[0, 1]  # noqa: E731
    return r(np.ones(len(d), bool)), r(k)


def boot(d):
    ps = d.pdb.unique(); g = {p: np.where(d.pdb.values == p)[0] for p in ps}
    dr, da = [], []
    for _ in range(B):
        x = d.iloc[np.concatenate([g[p] for p in rng.choice(ps, len(ps))])].reset_index(drop=True)
        full, w = r_within(x); dr.append(w - full)
        da.append(auco(x.sigma_e.values, x.abs_err.values) - auco(x.inv_phi.values, x.abs_err.values))
    ci = lambda z: (float(np.percentile(z, 2.5)), float(np.percentile(z, 97.5)))  # noqa: E731
    return ci(dr), ci(da)


mt = load("mega_test")
SETS = {"MegaScale-S": mt[mt.num_muts == 1], "FireProt-HF": load("fireprot_hf"), "SSYM": load("ssym"),
        "S669": load("s669"), "MegaScale-D": mt[mt.num_muts == 2], "PTMUL-D": load("ptmul_d")}
rows = []
for name, d in SETS.items():
    d = d.reset_index(drop=True); e = d.abs_err.values
    row = {"set": name, "n": len(d), "proteins": d.pdb.nunique()}
    for m in MEAS:
        row[f"auco_{m}"] = auco(d[m].values, e)
    for m in MEAS:
        row[f"rho_{m}"] = spearmanr(d[m], e)[0]
    row["ence"] = ence(d)
    row["r_full"], row["r_50"] = r_within(d)
    if B:
        (row["dr50_lo"], row["dr50_hi"]), (row["dauco_e_phi_lo"], row["dauco_e_phi_hi"]) = boot(d)
    rows.append(row); print(name, "done", flush=True)
t = pd.DataFrame(rows)
t.to_csv(OUT / "table_s6_uq_measures.csv", index=False)
print(t.round(3).to_string(index=False))
