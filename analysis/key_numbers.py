"""Every number quoted in the paper text and captions that no figure or table prints, written to
results/paper/key_numbers.json as {label: value} (rounded to 6 decimals, so the printed 2- or 3-decimal value is unambiguous; counts as integers; ranges and CIs as lists).
Reads the ensemble predictions and the outputs of attributions.py, fig1-4.py, extended_data.py and tables.py, so it runs
last. Not reproduced here: the training-set counts (186,617 singles, 85,253 doubles) and the S669 homolog statistics,
which come from the training data and not from the deposited predictions."""
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr
from common import (ASSETS, ATTR, CACHE, EDGES, FEATURES, INTER, PAPER, S_STAR, ddg_bins, ensemble, keep_mask, members, rmse_rmv, spearman)

N = {}


def put(label, v):
    if isinstance(v, (list, tuple)):
        v = [put(None, x) for x in v]
    elif isinstance(v, (bool, np.bool_)):
        v = bool(v)
    elif isinstance(v, (int, np.integer)):
        v = int(v)
    elif v is not None:
        v = round(float(v), 6)
    if label is not None:
        N[label] = v
    return v


def kept(d, c, within):
    return d[keep_mask(d.sigma_e.values, c, ddg_bins(d.mu.values)[0] if within else None)]


# ---------------------------------------------------------------------------------------------- accuracy
def accuracy(t):
    for lab, k in (("singles", 1), ("doubles", 2)):
        r = [pearsonr(m[m.num_muts == k].pred_ddg, m[m.num_muts == k].true_ddg)[0] for m in members("mega_test")]
        put(f"per-member Pearson r, MegaScale test {lab} (mean, SD over 8)", [np.mean(r), np.std(r)])
    s = t[t.num_muts == 1]
    put("median per-protein Spearman rho, MegaScale-S",
        np.median([spearmanr(g.mu, g.true_ddg)[0] for _, g in s.groupby("pdb")]))


# ---------------------------------------------------------------------------------------------- calibration, rejection
def calibration(t, v):
    put("MegaScale validation variants (pooled)", len(v))
    put("s* (sigma_e scale, MegaScale-val)", np.sqrt((v.err ** 2).mean() / (v.sigma_e ** 2).mean()))
    put("SD(gamma_s) scale, MegaScale-val", np.sqrt((v.err ** 2).mean() / (v.sd ** 2).mean()))
    s_sd = round(float(np.sqrt((v.err ** 2).mean() / (v.sd ** 2).mean())), 2)
    for lab, k in (("singles", 1), ("doubles", 2)):
        d = t[t.num_muts == k]; e = (d.true_ddg - d.mu).values
        put(f"ENCE raw sigma_e | {lab}", rmse_rmv(d.sigma_e.values, e)[2])
        put(f"ENCE s* sigma_e | {lab}", rmse_rmv(S_STAR * d.sigma_e.values, e)[2])
        put(f"ENCE scaled SD(gamma_s) | {lab}", rmse_rmv(s_sd * d.sd.values, e)[2])
    d = t[t.num_muts == 2]
    rmse = rmse_rmv(S_STAR * d.sigma_e.values, (d.true_ddg - d.mu).values)[1]
    put("RMSE range across sigma_e deciles | doubles", [rmse.min(), rmse.max()])
    folds = []
    for ds in ("fireprot_hf", "ssym", "s669"):
        d = ensemble(ds); rmse = rmse_rmv(S_STAR * d.sigma_e.values, d.err.values)[1]; folds.append(rmse[-1] / rmse[0])
    put("RMSE fold change, highest vs lowest sigma_e decile, FireProt-HF/SSYM/S669 (min, max)", [min(folds), max(folds)])
    s = t[t.num_muts == 1].reset_index(drop=True)
    put("rho(sigma_e, |mu|) | singles", spearman(s.sigma_e, s.mu.abs()))
    put("MAE, all | singles", s.abs_err.mean())
    put("MAE, 10% kept by sigma_e (global) | singles", kept(s, 0.1, False).abs_err.mean())
    k50 = kept(s, 0.5, False)
    b = np.digitize(k50.mu.values, EDGES[1:-1], right=True)          # 1: -0.5..0.5, 3: 1.5..3
    put("share of kept in -0.5..0.5, 50% kept by sigma_e (global) | singles", (b == 1).mean())
    put("share of kept in 1.5..3, 50% kept by sigma_e (global) | singles", (b == 3).mean())
    r = lambda d: np.corrcoef(d.mu, d.true_ddg)[0, 1]  # noqa: E731
    put("Pearson r, 10% kept (global) | singles", r(kept(s, 0.1, False)))
    put("Pearson r, 50% kept (within bins) | singles", r(kept(s, 0.5, True)))
    put("Pearson r, 10% kept (within bins) | singles", r(kept(s, 0.1, True)))
    pb = pd.read_csv(INTER / "per_bin.csv"); ps = pb[pb.set == "singles"].set_index("bin")
    put("within-bin MAE reduction at 50%, predicted <= -0.5 | singles", ps.loc["<=-0.5", "reldrop50_sigma"])
    put("variants predicted <= -0.5 | singles", ps.loc["<=-0.5", "n"])
    put("within-bin MAE reduction at 50%, predicted -0.5..0.5 | singles", ps.loc["-0.5..0.5", "reldrop50_sigma"])
    f = ensemble("fireprot_hf")
    put("Pearson r, 10% kept (within bins) | FireProt-HF", r(kept(f, 0.1, True)))
    red = lambda x: 1 - kept(x, 0.5, True).abs_err.mean() / x.abs_err.mean()  # noqa: E731
    rng = np.random.default_rng(8); ps = f.pdb.unique(); g = {p: np.where(f.pdb.values == p)[0] for p in ps}   # seed of the original analysis
    bs = [red(f.iloc[np.concatenate([g[p] for p in rng.choice(ps, len(ps))])].reset_index(drop=True)) for _ in range(1000)]
    put("MAE reduction within bins at 50% kept [95% protein-bootstrap CI] | FireProt-HF", [red(f)] + list(np.percentile(bs, [2.5, 97.5])))
    s6 = pd.read_csv(PAPER / "Supplementary_Table_S6.csv").set_index("set")
    put("95% CI of r_50% - r_full | FireProt-HF", [s6.loc["FireProt-HF", "dr50_lo"], s6.loc["FireProt-HF", "dr50_hi"]])
    for lab, k in (("singles", 1), ("doubles", 2)):
        d = t[t.num_muts == k]
        w = np.array([spearman(g.sigma_e, g.abs_err) for _, g in d.groupby("pdb") if len(g) >= 15])
        put(f"within-protein rho(sigma_e, |error|) | {lab} (mean, n > 0, n proteins)", [w.mean(), (w > 0).sum(), len(w)])
    d = t[t.num_muts == 2].reset_index(drop=True); kd = kept(d, 0.5, True)
    pr = lambda x: np.mean([np.corrcoef(g.mu, g.true_ddg)[0, 1] for _, g in x.groupby("pdb")])  # noqa: E731
    put("mean per-protein Pearson r, all vs 50% kept within bins | doubles", [pr(d), pr(kd)])


# ---------------------------------------------------------------------------------------------- utility
def utility(t):
    sb = pd.read_csv(INTER / "selection_bootstrap.csv").set_index(["set", "task", "ranking"])
    for s in ("MegaScale-S", "FireProt-HF"):
        for task, what in (("neutral", "non-neutral among top 20% predicted neutral"), ("stab", "destabilizing among top 5 per protein")):
            put(f"% {what}, mu only vs sigma_e | {s}", [sb.loc[(s, task, "mu_only"), "pct_wrong"], sb.loc[(s, task, "sigma_e"), "pct_wrong"]])
            g = sb.loc[(s, task, "sigma_e_minus_mu")]
            put(f"paired difference (points) [95% CI], {what} | {s}", [g.pct_wrong, g.ci_lo, g.ci_hi])
    pp = pd.read_csv(INTER / "per_protein_N15.csv")
    dd = pp[pp.set == "MegaScale test doubles"]
    hi, lo = dd[dd.r > 0.70], dd[dd.r < 0.50]
    put("MegaScale-D proteins with r > 0.70 (n, of, mean r)", [len(hi), len(dd), hi.r.mean()])
    put("MegaScale-D proteins with r < 0.50 (n, of, mean r)", [len(lo), len(dd), lo.r.mean()])
    o = dd.sort_values("sigma_intra")
    put("MegaScale-D mean r, six lowest vs six highest mean sigma_e proteins", [o.r.iloc[:6].mean(), o.r.iloc[-6:].mean()])
    fp = pp[pp.set == "FireProt-HF singles"]
    put("FireProt-HF proteins with mean sigma_e > 0.6 (n, of)", [(fp.sigma_intra > 0.6).sum(), len(fp)])
    th = json.load(open(ATTR / "protein_thresholds.json"))
    m15 = {k: next(c for c in v if c["nmin"] == 15) for k, v in th.items()}
    put("mean sigma_e vs per-protein r, MegaScale-S (r, p)", [m15["MegaScale test singles"]["pearson"], m15["MegaScale test singles"]["p"]])
    put("mean sigma_e vs per-protein r, MegaScale-D (r, p, proteins)",
        [m15["MegaScale test doubles"]["pearson"], m15["MegaScale test doubles"]["p"], m15["MegaScale test doubles"]["n_prot"]])
    s, d = t[t.num_muts == 1], t[t.num_muts == 2]
    put("mean sigma_e, doubles vs singles (relative change)", d.sigma_e.mean() / s.sigma_e.mean() - 1)
    put("MAE, doubles vs singles (relative change)", d.abs_err.mean() / s.abs_err.mean() - 1)
    # pooled over the five benchmarks: within-dataset percentile ranks, one-sided permutation within dataset
    pp = pp.copy()
    pp["rs"] = pp.groupby("set").sigma_intra.transform(lambda x: rankdata(x) / len(x))
    pp["rr"] = pp.groupby("set").r.transform(lambda x: rankdata(x) / len(x))
    rho = spearmanr(pp.rs, pp.rr)[0]; rng = np.random.default_rng(0)
    perm = np.array([spearmanr(pp.rs, pp.groupby("set").rr.transform(lambda x: rng.permutation(x.values)))[0] for _ in range(5000)])
    put("pooled rho(mean sigma_e, per-protein r) (rho, permutation p, proteins)", [rho, (np.sum(perm <= rho) + 1) / 5001, len(pp)])
    pos = pd.read_csv(INTER / "positional_per_protein.csv")
    put("per-position rho(sigma_e, MAE), MegaScale-S (n > 0, of, median, mean, min, max)",
        [(pos.spearman > 0).sum(), len(pos), pos.spearman.median(), pos.spearman.mean(), pos.spearman.min(), pos.spearman.max()])
    k = pos[pos.pdb == "2K5H"].iloc[0]
    put("per-position r and rho(sigma_e, MAE), 2K5H", [k.pearson, k.spearman])
    e5 = json.load(open(INTER / "ed5_numbers.json"))["B"]
    put("per-position rho(g0, MAE) (median, n > 0)", e5["rho_g0"])
    put("per-position rho(g - g0, MAE) (median, n > 0)", e5["rho_gm"])


# ---------------------------------------------------------------------------------------------- epistasis
def epistasis(t):
    K = json.load(open(INTER / "epistasis.json"))
    d = pd.read_csv(ATTR / "epistasis_per_variant.csv").dropna(subset=["E_exp", "E_pred"])
    put("doubles with both singles measured (n, share of MegaScale-D)", [K["n"], K["n"] / (t.num_muts == 2).sum()])
    put("rho(ddG_AB, ddG_A + ddG_B), measured", spearman(d.true_ddg, d.add_exp))
    put("rho(E_exp, ddG_A + ddG_B)", spearman(d.E_exp, d.add_exp))
    put("rho(E_calc, E_exp), all", K["rho_all"])
    for b, g in K["bins"].items():
        put(f"rho(E_calc, E_exp) [95% CI], {b}", [g["rho"]] + g["rho_ci"])
    put("site pairs per distance bin", [g["n_site_pairs"] for g in K["bins"].values()])
    for b, g in K["bins"].items():
        put(f"partial rho(E_calc, E_exp | ddG_A + ddG_B) [95% site-pair CI], {b}", [g["partial"]] + g["partial_ci"])
    put("rho(ddG_AB), direct vs summed singles, and proteins with direct higher",
        [K["rank_full"], K["rank_add_pred"], K["per_protein_full_gt_add"], K["n_proteins"]])
    # Extended Data Fig. 1A: the assay floor is dG = -1, so a double is censored when its additive dG,
    # dG_wt - (ddG_A + ddG_B), is below -1. dG_wt = mean dG_ML of the wild-type rows per protein (assets/).
    w = pd.read_csv(ASSETS / "megascale_test_dG_wt.csv")
    d = d.merge(w, on="pdb"); inr = (d.dG_wt - d.add_exp) > -1; i = d[inr]
    slope = lambda x: np.polyfit(x.add_exp, x.true_ddg, 1)[0]  # noqa: E731
    put("pairs whose additive dG is below the assay floor of -1 (share)", 1 - inr.mean())
    put("pairs with additive dG above -1 (in range)", len(i))
    put("slope of ddG_AB on ddG_A + ddG_B, all vs in range", [slope(d), slope(i)])
    put("mean E_exp, all vs in range", [d.E_exp.mean(), i.E_exp.mean()])


# ---------------------------------------------------------------------------------------------- attribution
def attribution():
    A = json.load(open(ATTR / "numbers.json")); bs = json.load(open(ATTR / "burial_shifts.json"))
    for k in ("seed agreement, feature importance ranks | mu", "seed agreement, feature importance ranks | log sigma_e",
              "seed agreement, per-variant median | mu", "seed agreement, per-variant median | log sigma_e",
              "electrostatics: share of |attribution| in charge-changing singles",
              "polar solvation attribution, charge introduced | core", "polar solvation attribution, charge introduced | surface",
              "rho(g0, |mu|)", "rho(g-g0, |mu|)", "rho(g, log sigma_e) | singles", "rho(g, log sigma_e) | doubles",
              "median |mu_null| | singles", "median |mu_null| | doubles", "completeness error, 99th percentile | mu",
              "completeness error, max | mu", "completeness error, max | log sigma_e"):
        put(k, A[k])
    for f in ("Hydrophobicity", "Volume", "VdW Clashes", "Polar Solvation"):
        put(f"driving shift, all singles | {f}", bs[f]["all"]["shift"])
    put("driving shift counts (destabilizing, stabilizing) | core, boundary, surface",
        [[c["destabilizing"], c["stabilizing"]] for c in bs["_counts"].values()])
    loc = A["environment locality"]
    put("environment attribution per node: site, > 9 A, ratio [95% CI]",
        [loc["env_per_node_share"][0], loc["env_per_node_share"][3], loc["env_site_over_periphery"]] + loc["ci"])
    T = A["predicted-tier mean attributions"]
    st = {f: v["stabilizing"] for f, v in T["singles"].items()}; de = {f: v["destabilizing"] for f, v in T["singles"].items()}
    put("most negative mean attribution in predicted-stabilizing singles", min(st.values()))
    put("largest mean attribution in predicted-destabilizing singles", max(de.values()))
    put("VdW Clashes, predicted stabilizing vs destabilizing | singles", [st["VdW Clashes"], de["VdW Clashes"]])
    put("Volume driving shift, doubles (and ratio to singles)", [T["doubles"]["Volume"]["shift"], T["doubles"]["Volume"]["shift"] / T["singles"]["Volume"]["shift"]])
    put("Hydrophobicity in predicted-destabilizing, doubles vs singles",
        [T["doubles"]["Hydrophobicity"]["destabilizing"], T["singles"]["Hydrophobicity"]["destabilizing"]])
    put("VdW Clashes, predicted stabilizing vs destabilizing | doubles",
        [T["doubles"]["VdW Clashes"]["stabilizing"], T["doubles"]["VdW Clashes"]["destabilizing"]])
    vs = pd.read_csv(ATTR / "variance_shares.csv").set_index(["subset", "feature"])
    for sub in ("singles", "doubles"):
        g = vs.loc[(sub, "Volume")]
        put(f"Volume share of var(mu attribution) [95% CI] | {sub}", [g.share, g.ci_lo, g.ci_hi])
    sh = A["site share of var(log sigma_e)"]
    for sub in ("singles", "doubles"):
        put(f"site share of var(log sigma_e) [95% CI] | {sub}", [sh[sub]["share"]] + sh[sub]["ci"])
    put("substitution share of var(log sigma_e) | doubles", 1 - sh["doubles"]["share"])
    for b in ("core", "boundary", "surface"):
        put(f"mean sigma_e | {b}", A[f"mean sigma_e | {b}"])
        g = A[f"mean g-g0 | {b}"]; put(f"mean g - g0 [95% CI] | {b}", [g["mean"]] + g["ci"])
    put("within-class rho(mu, log sigma_e attribution): VdW Clashes, Electrostatics, Hydrogen Bonds",
        list(A["within-class rho(mu attribution, log sigma_e attribution)"].values()))
    cs = A["class sigma"]
    nxt = max(v["sigma_e"] for k, v in cs.items() if k != "to Pro")
    put("mean sigma_e: to Pro vs next class", [cs["to Pro"]["sigma_e"], nxt])
    put("to Pro: mean g - g0 [95% CI] and fold change exp(g - g0)", [cs["to Pro"]["mean_gm"]] + cs["to Pro"]["mean_gm_ci"] + [np.exp(cs["to Pro"]["mean_gm"])])
    cl = pd.read_csv(ATTR / "classes.csv").set_index("cls")
    put("to Pro: mean Cyclic attribution to log sigma_e", cl.loc["to Pro", "sig:Cyclic"])
    v = pd.read_csv(CACHE / "megascale_test" / "variants.csv")
    imp = np.abs(np.load(CACHE / "megascale_test" / "attr_mut_mu.npz")["F_tot"][(v.n_mutated == 1).values]).mean(0)
    six = ["Hydrophobicity", "Volume", "VdW Clashes", "VdW Energy", "Polar Solvation", "Electrostatics"]
    put("share of total mean |mu attribution| carried by the six Fig. 5A features | singles",
        imp[[FEATURES.index(f) for f in six]].sum() / imp.sum())
    put("error detection AUC: baseline, with attributions, delta", list(A["error detection AUC, high-sigma_e singles"].values()))


def overview():
    f1 = json.load(open(INTER / "fig1_numbers.json"))
    ig = np.load(INTER / "2k5h_pos40_ig.npz", allow_pickle=True)
    put("Fig. 1: graph nodes around 2K5H L40", len(ig["v0_res_id"]))
    put("Fig. 1C: variants in the R33-V46 window", f1["C_n_variants"])
    D = f1["D"]
    put("Fig. 1D: L40D mu, measured, sigma_e, s* sigma_e", [D["mu"], D["exp"], D["sig"], D["sig"] * S_STAR])
    put("Fig. 1D: L40D delta mu, mu_null, delta log sigma_e", [D["dmu"], D["mu0"], D["dls"]])


def main():
    t, v = ensemble("mega_test"), ensemble("mega_val")
    accuracy(t); calibration(t, v); utility(t); epistasis(t); attribution(); overview()
    json.dump(N, open(PAPER / "key_numbers.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
