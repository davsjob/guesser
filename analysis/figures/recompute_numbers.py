"""Numbers quoted in the figures, recomputed from the predictions and the MegaScale explanation file.
  1. L40D (Fig. 1D): mu, sigma_e, measured ddG, calibrated sigma_e = sigma_e x s* (s* = 1.708, fitted on MegaScale-val singles).
  2. MegaScale-S protein flagging (Extended Data Fig. 5A): per protein (>= 15 test singles, forward) Pearson r(mu, ddG) and
     mean sigma_e; Pearson r of the two across proteins. Checked against deepdive_protein_flagging/per_protein_N15.csv.
  3. Per-position link (Extended Data Fig. 5B): per protein, per position (singles, forward), mean MAE, mean sigma_e, mean
     site baseline g0 = f0_mut_epistemic and mean substitution part g - g0 = f_mut_epistemic - f0_mut_epistemic (mutation IG
     of log sigma_e, 8-seed ensemble mean); Spearman rho of MAE against each across positions; medians over proteins.
Writes data/recomputed_numbers.json and data/positional_g0_vs_mae.csv. Needs data/2k5h_pos40_ig.npz (fig1_extract_ig.py).
Usage: python recompute_numbers.py"""
import ast, glob, json, os, sys
import numpy as np, pandas as pd, h5py
from scipy.stats import pearsonr, spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figpaths import A3, DATA, H5_MEGASCALE, PRED, S_STAR as S_E
out = {}

# 1. L40D
IG = np.load(DATA + "2k5h_pos40_ig.npz", allow_pickle=True)
j = [i for i, m in enumerate(IG["mutation"]) if ast.literal_eval(str(m))[0][3] == "ASP"][0]
sig = float(IG["intra_epistemic_std"][j]); mu, y = float(IG["pred_mu"][j]), float(IG["true_ddg"][j])
out["L40D"] = dict(mu=round(mu, 3), sigma_e=round(sig, 3), measured=round(y, 3), s_star=S_E, sigma_e_calibrated=round(sig * S_E, 3),
                   abs_error=round(abs(y - mu), 3), error_in_calibrated_sigmas=round(abs(y - mu) / (sig * S_E), 2))

# 2. MegaScale-S per-protein flagging
seeds = [pd.read_csv(f) for f in sorted(glob.glob(PRED + "/mega_test_predictions_S*.csv"))]
seeds = [d[d.direction == "Forward"].reset_index(drop=True) for d in seeds]; assert len(seeds) == 8
st = lambda c: np.stack([s[c].values for s in seeds])
v, a, b = np.maximum(st("v"), 1e-6), np.maximum(st("alpha"), 1 + 1e-6), st("beta")
t = seeds[0][["pdb", "mutation", "true_ddg", "num_muts"]].copy(); t["mu"] = st("pred_ddg").mean(0); t["se"] = np.sqrt((b / (v * (a - 1))).mean(0))
s1 = t[t.num_muts == 1]; rows = []
for p, g in s1.groupby("pdb"):
    if len(g) >= 15: rows.append(dict(pdb=p, n=len(g), r=pearsonr(g.true_ddg, g.mu)[0], sigma=g.se.mean()))
pp = pd.DataFrame(rows); r, pv = pearsonr(pp.sigma, pp.r)
ref = pd.read_csv(A3 + "deepdive_protein_flagging/per_protein_N15.csv"); ref = ref[ref.set == "MegaScale test singles"]
m = pp.merge(ref[["pdb", "r", "sigma_intra"]], on="pdb", suffixes=("", "_ref"))
out["MegaScaleS_flagging"] = dict(r=round(r, 3), p=round(pv, 4), n_proteins=len(pp),
    max_abs_diff_vs_per_protein_N15=dict(r=round(float((m.r - m.r_ref).abs().max()), 4), sigma=round(float((m.sigma - m.sigma_intra).abs().max()), 4)))

# 3. per-position rho with MAE: sigma_e, g0, g - g0 (singles)
f = h5py.File(H5_MEGASCALE, "r")
h = pd.DataFrame(dict(pdb=f["mutation/pdb"][:].astype(str), mutation=f["mutation/mutation"][:].astype(str), n=f["mutation/n_mutated"][:],
                      true=f["mutation/true_ddg"][:], mu=f["prediction/pred_mu"][:], se=f["prediction/intra_epistemic_std"][:],
                      g0=f["ig/f0_mut_epistemic"][:], g=f["ig/f_mut_epistemic"][:]))
h = h[h.n == 1].copy(); h["pos"] = h.mutation.map(lambda s: ast.literal_eval(s)[0][2]); h["ae"] = (h.true - h.mu).abs(); h["gm"] = h.g - h.g0
P = h.groupby(["pdb", "pos"]).agg(mae=("ae", "mean"), se=("se", "mean"), g0=("g0", "mean"), gm=("gm", "mean")).reset_index()
rows = []
for p, g in P.groupby("pdb"):
    rows.append(dict(pdb=p.replace(".pdb", ""), npos=len(g), rho_sigma=spearmanr(g.se, g.mae)[0], rho_g0=spearmanr(g.g0, g.mae)[0], rho_gm=spearmanr(g.gm, g.mae)[0]))
G = pd.DataFrame(rows); G.to_csv(DATA + "positional_g0_vs_mae.csv", index=False)
out["positional"] = dict(n_proteins=len(G), median=dict(sigma_e=round(G.rho_sigma.median(), 3), g0=round(G.rho_g0.median(), 3), g_minus_g0=round(G.rho_gm.median(), 3)),
    n_positive=dict(sigma_e=int((G.rho_sigma > 0).sum()), g0=int((G.rho_g0 > 0).sum()), g_minus_g0=int((G.rho_gm > 0).sum())),
    rho_2K5H=dict(zip(["sigma_e", "g0", "g_minus_g0"], [round(float(x), 3) for x in G[G.pdb == "2K5H"][["rho_sigma", "rho_g0", "rho_gm"]].values[0]])))
json.dump(out, open(DATA + "recomputed_numbers.json", "w"), indent=1); print(json.dumps(out, indent=1))
