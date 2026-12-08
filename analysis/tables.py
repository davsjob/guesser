"""Table 1 (GUESSER columns) and Supplementary Tables S3-S7, written to results/paper/ under their paper names.

  Table 1   accuracy of the eight-model ensemble (mean of the members' mu, forward rows) on every benchmark
  S3        Spearman rho per double-mutant DMS assay
  S4        protein-level flagging across minimum-variant thresholds (attributions.py protein_thresholds.json)
  S5        component ablations (seeds 42-45 of $GUESSER_DATA/ablations/<config>/); also intermediate/ablation_table.csv
            (long, full precision; Extended Data Fig. 2)
  S6        error ranking, calibration and within-bin filtering across benchmarks, with protein-bootstrap CIs
  S7        burial-dependent driving shifts of the six dominant features (attributions.py burial_shifts.json)"""
import json
import sys
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from common import (ATTR, DATA, INTER, PAPER, S_STAR, auco, ddg_bins, ensemble, keep_mask, rmse_rmv)

def f2(x, sign=False):
    """2 dp from the 3-dp value in the JSON, half away from zero, as in the paper (0.145 -> 0.15)."""
    q = Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{q:+}" if sign else f"{q}"


SETS = {"MegaScale-S": ("mega_test", 1), "FireProt-HF": ("fireprot_hf", None), "SSYM": ("ssym", None),
        "S669": ("s669", None), "MegaScale-D": ("mega_test", 2), "PTMUL-D": ("ptmul_d", None)}


def benchmarks():
    """Ensemble rows of the six benchmarks (Table 1 order)."""
    cache = {}
    out = {}
    for name, (ds, k) in SETS.items():
        if ds not in cache: cache[ds] = ensemble(ds)
        d = cache[ds]
        out[name] = (d[d.num_muts == k] if k else d).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------------------------- Table 1, S3
def table1(B):
    rows = []
    for name, d in B.items():
        d = d.dropna(subset=["true_ddg"])
        rows.append(dict(dataset=name, n=len(d), r=pearsonr(d.true_ddg, d.mu)[0], rho=spearmanr(d.true_ddg, d.mu)[0],
                         rmse=float(np.sqrt(((d.mu - d.true_ddg) ** 2).mean()))))
    DMS = [("avGFP", "dms_avgfp"), ("cgreGFP", "dms_cgregfp"), ("ppluGFP2", "dms_pplugfp2"),
           ("amacGFP", "dms_amacgfp"), ("HIS3", "dms_his3"), ("KRAS", "dms_kras")]
    dms = []
    for a, k in DMS:
        d = ensemble(k).dropna(subset=["true_ddg"])
        dms.append(dict(assay=a, n=len(d), rho=spearmanr(d.true_ddg, d.mu)[0]))
    dms = pd.DataFrame(dms)
    dms.loc[len(dms)] = dict(assay="Mean", n=int(dms.n.sum()), rho=dms.rho.mean())
    rows.append(dict(dataset="DMS, six assays", n=int(dms.n.iloc[-1]), r=np.nan, rho=dms.rho.iloc[-1], rmse=np.nan))
    pd.DataFrame(rows).to_csv(PAPER / "Table_1.csv", index=False, float_format="%.4f")
    dms.to_csv(PAPER / "Supplementary_Table_S3.csv", index=False, float_format="%.4f")


# ---------------------------------------------------------------------------------------------- S4
def table_s4():
    th = json.load(open(ATTR / "protein_thresholds.json"))
    p_ = lambda p: "<0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.01 else f"{p:.2f}")  # noqa: E731
    rows = []
    for name, key in [("FireProt-HF", "FireProt-HF singles"), ("PTMUL-D", "PTMUL-D doubles")]:
        cells = th[key]
        rows.append({"Minimum variants per protein": f"{name}, proteins",
                     **{str(c["nmin"]): (str(c["n_prot"]) if "pearson" in c else "--") for c in cells}})
        rows.append({"Minimum variants per protein": f"{name}, r (p)",
                     **{str(c["nmin"]): (f"{f2(c['pearson'])} ({p_(c['p'])})" if "pearson" in c else "--") for c in cells}})
    pd.DataFrame(rows).to_csv(PAPER / "Supplementary_Table_S4.csv", index=False)


# ---------------------------------------------------------------------------------------------- S5 ablations
def table_s5():
    """Pearson r of mu vs measured ddG (forward rows) per seed for the full model and the 12 ablations, then mean and SD
    (ddof 1) over seeds and the change vs the full model. "Fwd + rev" = mean(mu_fwd) + mean(mu_rev) on SSYM."""
    CONFIGS = {"full": "Full model", "singles_only": "Singles only", "madrax_only": "MadraX features only",
               "no_madrax": "No MadraX features", "no_physics": "No physics module", "no_epistasis": "No epistasis module",
               "edl_0.01": "EDL lambda = 0.01", "edl_0.1": "EDL lambda = 0.1", "edl_1.0": "EDL lambda = 1.0",
               "radius_7": "Radius 7 A", "radius_11": "Radius 11 A", "radius_13": "Radius 13 A", "radius_15": "Radius 15 A"}
    FILES = {"fireprot_hf": "FireProt-HF", "ssym": "SSYM", "ssym_rev": "SSYM-Rev", "s669": "S669", "ptmul_d": "PTMUL-D"}
    COLS = ["MegaScale-S", "MegaScale-D", "FireProt-HF", "SSYM", "SSYM-Rev", "S669", "PTMUL-D"]

    def forward(cfg, ds, seed):
        f = DATA / "ablations" / cfg / f"{ds}_predictions_S{seed}.csv"
        if not f.exists():
            sys.exit(f"missing {f} (download the ablations folder of the data deposit)")
        d = pd.read_csv(f)
        return d[d.direction == "Forward"]
    rows = []
    for cfg in CONFIGS:
        for s in (42, 43, 44, 45):
            rec = {"config": cfg, "seed": s}
            m = forward(cfg, "mega_test", s)
            parts = {"MegaScale-S": m[m.num_muts == 1], "MegaScale-D": m[m.num_muts >= 2]}
            parts.update({name: forward(cfg, ds, s) for ds, name in FILES.items()})
            for name, x in parts.items():
                rec[name] = pearsonr(x.pred_ddg, x.true_ddg)[0]
            rec["fwd_plus_rev"] = parts["SSYM"].pred_ddg.mean() + parts["SSYM-Rev"].pred_ddg.mean()
            rows.append(rec)
    per = pd.DataFrame(rows)
    tab = pd.DataFrame([{"config": c, "label": CONFIGS[c], "set": s, "mean_r": per[per.config == c][s].mean(),
                         "sd_r": per[per.config == c][s].std(ddof=1)} for c in CONFIGS for s in COLS + ["fwd_plus_rev"]])
    tab["delta_vs_full"] = tab.mean_r - tab.set.map(tab[tab.config == "full"].set_index("set").mean_r)
    tab.to_csv(INTER / "ablation_table.csv", index=False)
    wide = []
    for c in CONFIGS:
        t = tab[tab.config == c].set_index("set")
        row = {"Configuration": CONFIGS[c]}
        for s in COLS:
            row[s] = (f"{t.mean_r[s]:.3f} +- {t.sd_r[s]:.3f}" if c == "full" else f"{t.mean_r[s]:.3f} ({t.delta_vs_full[s]:+.3f})")
        row["Fwd + rev"] = f"{t.mean_r['fwd_plus_rev']:+.2f}"
        wide.append(row)
    pd.DataFrame(wide).to_csv(PAPER / "Supplementary_Table_S5.csv", index=False)


# ---------------------------------------------------------------------------------------------- S6 uncertainty measures
def table_s6(B, nboot=1000):
    """AUCO and Spearman rho with |error| of sigma_a, sigma_e and 1/Phi; ENCE of s* sigma_e over deciles; r_50% = Pearson r
    after keeping the 50% lowest-sigma_e predictions within each predicted-ddG bin. 95% protein-bootstrap CIs
    (default_rng(0), one stream over the sets) of r_50% - r_full and of AUCO(sigma_e) - AUCO(1/Phi)."""
    rng = np.random.default_rng(0)
    MEAS = ["sigma_a", "sigma_e", "inv_phi"]

    def r_within(d):
        k = keep_mask(d.sigma_e.values, 0.5, ddg_bins(d.mu.values)[0])
        return np.corrcoef(d.mu.values, d.true_ddg.values)[0, 1], np.corrcoef(d.mu.values[k], d.true_ddg.values[k])[0, 1]
    ci = lambda z: (float(np.percentile(z, 2.5)), float(np.percentile(z, 97.5)))  # noqa: E731
    rows = []
    for name, d in B.items():
        e = d.abs_err.values
        row = {"set": name, "n": len(d), "proteins": d.pdb.nunique()}
        row.update({f"auco_{m}": auco(d[m].values, e) for m in MEAS})
        row.update({f"rho_{m}": spearmanr(d[m], e)[0] for m in MEAS})
        row["ence"] = rmse_rmv(S_STAR * d.sigma_e.values, (d.mu - d.true_ddg).values)[2]
        row["r_full"], row["r_50"] = r_within(d)
        ps = d.pdb.unique(); g = {p: np.where(d.pdb.values == p)[0] for p in ps}
        dr, da = [], []
        for _ in range(nboot):
            x = d.iloc[np.concatenate([g[p] for p in rng.choice(ps, len(ps))])].reset_index(drop=True)
            full, w = r_within(x); dr.append(w - full)
            da.append(auco(x.sigma_e.values, x.abs_err.values) - auco(x.inv_phi.values, x.abs_err.values))
        (row["dr50_lo"], row["dr50_hi"]), (row["dauco_e_phi_lo"], row["dauco_e_phi_hi"]) = ci(dr), ci(da)
        rows.append(row)
    pd.DataFrame(rows).to_csv(PAPER / "Supplementary_Table_S6.csv", index=False)


# ---------------------------------------------------------------------------------------------- S7 burial shifts
def table_s7():
    bs = json.load(open(ATTR / "burial_shifts.json"))
    rows = [{"Feature": f, **{b.capitalize(): f"{f2(bs[f][b]['shift'], True)} [{f2(bs[f][b]['lo'])}, {f2(bs[f][b]['hi'])}]"
                              for b in ("core", "boundary", "surface")}}
            for f in ["Hydrophobicity", "Volume", "VdW Clashes", "Polar Solvation", "Hydrophobic Solvation", "VdW Energy"]]
    pd.DataFrame(rows).to_csv(PAPER / "Supplementary_Table_S7.csv", index=False)


def main():
    B = benchmarks()
    table1(B); table_s4(); table_s5(); table_s6(B); table_s7()


if __name__ == "__main__":
    main()
