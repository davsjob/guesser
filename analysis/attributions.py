"""Explanation files (H5) -> per-variant cache, and every attribution quantity that a figure, table or quoted number uses.

    python attributions.py            # cache (skipped where it exists; SKIP_EXTRACT=1 skips the H5 reads) + outputs

Cache (results/cache/<dataset>/): variants.csv (one row per variant: predictions, uncertainty, IG scalars, parsed
mutation; MegaScale also RSA, burial class and site distance), and for MegaScale geom.npz (per-variant feature change),
attr_<key>.npz (feature attributions summed over residues, attribution mass per distance shell) and seeds_<key>.npz
(per-member feature attributions and their per-variant rank agreement).
Outputs:
  attribution/epistasis_per_variant.csv   non-additivity of MegaScale-D (Fig. 2C-D, Extended Data Fig. 1)
  attribution/classes.csv                 class mean attributions to mu and log sigma_e (Fig. 5D-E)
  attribution/rule_curves.csv             attribution vs feature change by burial (Fig. 5A-B)
  attribution/variance_shares.csv         variance share of mu attributions per feature (Extended Data Fig. 6A)
  attribution/burial_shifts.json          driving shifts by burial, 95% CIs (Table S7)
  attribution/protein_thresholds.json     protein flagging per minimum-variant threshold (Table S4)
  attribution/numbers.json                site share (Fig. 5C), class sigma (Fig. 5E), locality (Extended Data Fig. 6B)
                                          and the attribution numbers quoted in the text
  intermediate/per_protein_N15.csv        per-protein accuracy and mean sigma_e (Fig. 4C-D, Extended Data Fig. 5A)
  intermediate/positional_g0_vs_mae.csv   per-position rho of MAE with sigma_e, g0, g - g0 (Extended Data Fig. 5B)
  intermediate/2k5h_pos40_ig.npz          per-node attributions of the 2K5H L40X variants (Fig. 1)
Conventions: ddG > 0 = destabilizing; "mut" = mutation IG (sums to mu - mu_null), "ctx" = environment IG; sigma_e =
intra_epistemic_std; g = f_mut_epistemic (mean over members of log sigma), g0 = f0_mut_epistemic (site baseline).
Confidence intervals: protein bootstrap; each block below seeds its own generator as in the original analysis."""
import ast
import json
import os
import re

import h5py
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

from common import ATTR, CACHE, EXPL_DIR, FEATURES as F, INTER, REF_DIR, DATA, dump, r3

FI = {f: i for i, f in enumerate(F)}
DATASETS = {"megascale_test": "MegaScale test", "s669": "S669", "ssym": "Ssym", "ptmul": "PTMUL-D", "fphf": "FireProt-HF"}
MS = "megascale_test"
ATTR_KEYS = {"mut_mu": "signed_attr_mu", "ctx_mu": "signed_attr_mu_wt", "mut_epistemic": "signed_attr_epistemic",
             "ctx_epistemic": "signed_attr_epistemic_wt"}
SASA_IDX = 11
TIEN_MAX_ASA = {"ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0, "GLN": 225.0, "GLU": 223.0,
                "GLY": 104.0, "HIS": 224.0, "ILE": 197.0, "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0,
                "PRO": 159.0, "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0}
ONE = dict(zip(["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO",
                "SER", "THR", "TRP", "TYR", "VAL"], "ARNDCQEGHILKMFPSTWYV"))
CHARGE = {"ASP": -1, "GLU": -1, "LYS": 1, "ARG": 1}
HYD, POL = set("AVILMFWC"), set("STNQYH")
BUR = ("core", "boundary", "surface")
MUT_RE = re.compile(r"'([A-Za-z0-9])',\s*'([A-Z]{3})',\s*(-?\d+),\s*'([A-Z]{3})'")


# ============================================================================================== cache
def _dec(a):
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a], dtype=object)


def _h5(ds):
    return h5py.File(EXPL_DIR / f"{ds}_explanations.h5", "r")


def _segsum(arr, no):
    return np.add.reduceat(arr, no[:-1], axis=0)


def extract_variants(ds):
    f = _h5(ds)
    M, P, I = f["mutation"], f["prediction"], f["ig"]
    df = pd.DataFrame({"pdb": _dec(M["pdb"][:]), "mutation": _dec(M["mutation"][:]), "n_mutated": M["n_mutated"][:],
                       "n_nodes": M["n_nodes"][:], "true_ddg": M["true_ddg"][:]})
    for k in ["pred_mu", "pred_gamma_epi", "intra_epistemic_std", "inter_epistemic_std", "epistemic_std"]:
        df[k] = P[k][:]
    for k in ["f_mut_mu", "f0_mut_mu", "completeness_err_mut_mu", "f_ctx_mu", "f0_ctx_mu", "f_mut_epistemic",
              "f0_mut_epistemic", "completeness_err_mut_epistemic"]:
        df[k] = I[k][:]
    df = df.rename(columns={"f0_mut_mu": "mu_null"})
    df["abs_err"] = (df.pred_mu - df.true_ddg).abs()
    parsed = df.mutation.apply(MUT_RE.findall)
    df["wt1"] = parsed.apply(lambda p: p[0][1] if p else "")
    df["mt1"] = parsed.apply(lambda p: p[0][3] if p else "")
    df["pos1"] = parsed.apply(lambda p: int(p[0][2]) if p else -1)
    df["wt2"] = parsed.apply(lambda p: p[1][1] if len(p) > 1 else "")
    df["mt2"] = parsed.apply(lambda p: p[1][3] if len(p) > 1 else "")
    df["pos2"] = parsed.apply(lambda p: int(p[1][2]) if len(p) > 1 else -1)
    df["seq_sep"] = np.where(df.n_mutated == 2, (df.pos2 - df.pos1).abs(), np.nan)
    return df


def _pdb_ca(path):
    ca = {}
    with open(path) as fh:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")) and line[12:16].strip() == "CA":
                ca.setdefault((line[21], int(line[22:26]), line[26].strip()),
                              (float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return ca


def extract_geom():
    """MegaScale: Calpha distance of every node to the nearest mutated site (from the PDB structures), the distance of
    the two sites of a double, the per-variant feature change, and the RSA of the mutated site(s)."""
    f = _h5(MS)
    no = f["mutation/node_offset"][:]
    N = len(no) - 1
    var_node = np.repeat(np.arange(N), np.diff(no))
    ism = f["node/is_mutated"][:].astype(bool)
    pdir = DATA / "pdb" / "megascale"
    pdb = _dec(f["mutation/pdb"][:])
    chain, rid, icode = _dec(f["node/res_chain"][:]), f["node/res_id"][:], _dec(f["node/res_icode"][:])
    nm = f["mutation/n_mutated"][:]
    d, d12, cache = np.zeros(len(ism)), np.full(N, np.nan), {}
    for i in range(N):
        if pdb[i] not in cache:
            cache[pdb[i]] = _pdb_ca(pdir / pdb[i])
        ca, r = cache[pdb[i]], slice(no[i], no[i + 1])
        X = np.array([ca[(c, int(x), k.strip())] for c, x, k in zip(chain[r], rid[r], icode[r])])
        mi = np.where(ism[r])[0]
        d[r] = np.linalg.norm(X[:, None, :] - X[None, mi, :], axis=-1).min(1)
        if nm[i] == 2 and len(mi) == 2:
            d12[i] = float(np.linalg.norm(X[mi[0]] - X[mi[1]]))
    wt = f["node/raw_node_features_wt"][:].astype(np.float64)
    dx = f["node/raw_node_features_mt"][:].astype(np.float64) - wt
    maxasa = np.array([TIEN_MAX_ASA.get(r, 180.0) for r in _dec(f["node/res_name_3"][:])])
    nmut = np.maximum(np.bincount(var_node, weights=ism.astype(float), minlength=N), 1)
    rsa_mean = np.bincount(var_node, weights=wt[:, SASA_IDX] / maxasa * ism, minlength=N) / nmut
    np.savez_compressed(CACHE / MS / "geom.npz", node_dist=d.astype(np.float32), node_is_mut=ism, dx_all=_segsum(dx, no),
                        d12=d12, rsa_mean=rsa_mean)


def extract_attr(key):
    """Feature attributions summed over residues (F_tot), |attribution| mass and node count per distance shell
    (0 mutated site, 1 within 6 A, 2 6-9 A, 3 > 9 A)."""
    f = _h5(MS)
    no = f["mutation/node_offset"][:]
    N = len(no) - 1
    g = np.load(CACHE / MS / "geom.npz")
    d, ism = g["node_dist"], g["node_is_mut"]
    var_node = np.repeat(np.arange(N), np.diff(no))
    A = f["node"][ATTR_KEYS[key]][:].astype(np.float64)
    sh = np.where(ism, 0, np.where(d <= 6.0, 1, np.where(d <= 9.0, 2, 3)))
    mass = np.abs(A).sum(1)
    np.savez_compressed(CACHE / MS / f"attr_{key}.npz", F_tot=_segsum(A, no),
                        mass_shell=np.bincount(var_node * 4 + sh, weights=mass, minlength=N * 4).reshape(N, 4),
                        n_shell=np.bincount(var_node * 4 + sh, minlength=N * 4).reshape(N, 4))


def extract_seeds(key):
    """Per-member feature attributions F_seed [8, N, 23] and the per-variant mean pairwise Spearman agreement of the
    23-feature vectors across members (rank_feat)."""
    f = _h5(MS)
    no = f["mutation/node_offset"][:]
    D = f["node_per_seed"][ATTR_KEYS[key]]
    M = D.shape[0]
    F_seed = np.zeros((M, len(no) - 1, D.shape[2]), dtype=np.float32)
    for s in range(M):
        F_seed[s] = _segsum(D[s].astype(np.float32).astype(np.float64), no)
    R = np.apply_along_axis(rankdata, 2, F_seed)
    R = (R - R.mean(2, keepdims=True)) / (R.std(2, keepdims=True) + 1e-12)
    rank_feat = np.mean([np.mean(R[a] * R[b], axis=1) for a in range(M) for b in range(a + 1, M)], axis=0)
    np.savez_compressed(CACHE / MS / f"seeds_{key}.npz", rank_feat=rank_feat, F_seed=F_seed)


def build_cache():
    for ds in DATASETS:
        (CACHE / ds).mkdir(parents=True, exist_ok=True)
        if not (CACHE / ds / "variants.csv").exists():
            v = extract_variants(ds)
            if ds == MS:
                if not (CACHE / MS / "geom.npz").exists():
                    extract_geom()
                g = np.load(CACHE / MS / "geom.npz")
                v["rsa_mean"], v["d12"] = g["rsa_mean"], g["d12"]
                v["rsa_class"] = pd.cut(v.rsa_mean, [-np.inf, 0.2, 0.5, np.inf], labels=list(BUR), right=False)
            v.to_csv(CACHE / ds / "variants.csv", index=False)
            print(f"[cache] {ds}: {len(v)} variants")
    for key in ATTR_KEYS:
        if not (CACHE / MS / f"attr_{key}.npz").exists():
            extract_attr(key)
            print(f"[cache] attr_{key}")
    for key in ("mut_mu", "mut_epistemic"):
        if not (CACHE / MS / f"seeds_{key}.npz").exists():
            extract_seeds(key)
            print(f"[cache] seeds_{key}")


# ============================================================================================== helpers
def substitution_class(w3, m3):
    w, m = ONE.get(w3, "X"), ONE.get(m3, "X")
    if m == "P":
        return "to Pro"
    if w == "P":
        return "from Pro"
    if m == "G":
        return "to Gly"
    if w == "G":
        return "from Gly"
    cw, cm = CHARGE.get(w3, 0), CHARGE.get(m3, 0)
    if cw * cm < 0:
        return "charge reversal"
    if cw == 0 and cm != 0:
        return "charge introduced"
    if cw != 0 and cm == 0:
        return "charge removed"
    if cw != 0 and cm != 0:
        return "charge kept"
    if w in HYD and m in POL:
        return "hydrophobic→polar"
    if w in POL and m in HYD:
        return "polar→hydrophobic"
    if w in HYD and m in HYD:
        return "hydrophobic→hydrophobic"
    return "polar→polar"


def load_ms():
    v = pd.read_csv(CACHE / MS / "variants.csv")
    v["cls"] = [substitution_class(w, m) for w, m in zip(v.wt1, v.mt1)]
    v["cls2"] = [substitution_class(w, m) if isinstance(w, str) else "" for w, m in zip(v.wt2, v.mt2)]
    v["g"], v["g0"] = v.f_mut_epistemic, v.f0_mut_epistemic
    v["gm"] = v.g - v.g0
    v["site"] = v.pdb + "_" + v.pos1.astype(str) + np.where(v.n_mutated == 2, "_" + v.pos2.astype(str), "")
    A = {k: np.load(CACHE / MS / f"attr_{k}.npz")["F_tot"].astype(float) for k in ATTR_KEYS}
    DX = np.load(CACHE / MS / "geom.npz")["dx_all"]
    return v, A, DX


class PB:
    """Protein bootstrap as multinomial resampling weights (n draws) over the proteins of one set: every statistic
    computed from the same PB object uses the same draws, so differences between groups are paired."""

    def __init__(self, pdb, rng, n=2000):
        self.u, self.code = np.unique(np.asarray(pdb), return_inverse=True)
        P = len(self.u)
        self.W = rng.multinomial(P, np.full(P, 1.0 / P), size=n).astype(float)

    def sums(self, x, mask=None):
        x = np.asarray(x, float)
        m = np.ones(len(x), bool) if mask is None else np.asarray(mask, bool)
        return (np.bincount(self.code[m], weights=x[m], minlength=len(self.u)),
                np.bincount(self.code[m], minlength=len(self.u)).astype(float))

    def mean(self, x, mask=None):
        """(point estimate, bootstrap draws) of the mean of x over the rows in mask."""
        s, c = self.sums(x, mask)
        with np.errstate(invalid="ignore", divide="ignore"):
            return s.sum() / c.sum(), (self.W @ s) / (self.W @ c)


def boot_idx(pdb, n, rng):
    pdb = np.asarray(pdb)
    u = np.unique(pdb)
    by = {p: np.where(pdb == p)[0] for p in u}
    for _ in range(n):
        yield np.concatenate([by[p] for p in rng.choice(u, len(u))])


def skip_draws(pdb, n, rng):
    """Advance rng past n protein resamples that an analysis between two used blocks consumed."""
    u = np.unique(np.asarray(pdb))
    for _ in range(n):
        rng.choice(u, len(u))


def ci(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return [r3(np.percentile(d, 2.5)), r3(np.percentile(d, 97.5))]


def srho(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.nan if np.std(a) == 0 or np.std(b) == 0 else pearsonr(rankdata(a), rankdata(b))[0]


# feature-change bins for the response curves: 5 quantile bins per side of zero, values for discrete features
EPS = {f: (1e-6 if i < 12 else 0.05) for i, f in enumerate(F)}
NBIN, MIN_N = 5, 30


def change_bins(x, eps):
    if len(np.unique(np.round(x, 6))) <= 9:
        return np.round(x, 3).astype(str)
    neg, pos = x[x < -eps], x[x > eps]
    en = np.unique(np.quantile(neg, np.linspace(0, 1, NBIN + 1))) if len(neg) > NBIN * MIN_N else np.array([])
    ep = np.unique(np.quantile(pos, np.linspace(0, 1, NBIN + 1))) if len(pos) > NBIN * MIN_N else np.array([])
    lab = np.full(len(x), "0", dtype=object)
    if len(en):
        k = np.clip(np.searchsorted(en, x, side="right") - 1, 0, len(en) - 2)
        lab[x < -eps] = [f"n{j}" for j in k[x < -eps]]
    if len(ep):
        k = np.clip(np.searchsorted(ep, x, side="right") - 1, 0, len(ep) - 2)
        lab[x > eps] = [f"p{j}" for j in k[x > eps]]
    return lab


# ============================================================================================== analyses
def epistasis(v):
    """Experimental and predicted non-additivity of the MegaScale-D doubles whose singles are both measured / predicted."""
    s = v[v.n_mutated == 2].copy()
    exp_single = json.load(open(REF_DIR / "megascale_singles_lookup.json"))
    sv = v[v.n_mutated == 1]
    pred_single = {f"{p}::{ONE[w]}{pos}{ONE[mt]}": (mu, mn)
                   for p, w, pos, mt, mu, mn in zip(sv.pdb, sv.wt1, sv.pos1, sv.mt1, sv.pred_mu, sv.mu_null)}
    k1 = [f"{a}::{ONE[w]}{p}{ONE[t]}" for a, w, p, t in zip(s.pdb, s.wt1, s.pos1, s.mt1)]
    k2 = [f"{a}::{ONE[w]}{p}{ONE[t]}" for a, w, p, t in zip(s.pdb, s.wt2, s.pos2, s.mt2)]
    s["add_exp"] = [exp_single[a] + exp_single[b] if a in exp_single and b in exp_single else np.nan for a, b in zip(k1, k2)]
    s["add_pred"] = [pred_single[a][0] + pred_single[b][0] if a in pred_single and b in pred_single else np.nan
                     for a, b in zip(k1, k2)]
    s["add_pred_null"] = [pred_single[a][0] - pred_single[a][1] + pred_single[b][0] - pred_single[b][1]
                          if a in pred_single and b in pred_single else np.nan for a, b in zip(k1, k2)]
    s["E_exp"] = s.true_ddg - s.add_exp
    s["E_pred"] = s.pred_mu - s.add_pred
    s["E_pred_null"] = (s.pred_mu - s.mu_null) - s.add_pred_null
    s[["pdb", "mutation", "true_ddg", "pred_mu", "pred_gamma_epi", "mu_null", "d12", "seq_sep", "add_exp", "add_pred",
       "E_exp", "E_pred", "E_pred_null"]].to_csv(ATTR / "epistasis_per_variant.csv", index=False)


KEY_FEATS = ["Hydrophobicity", "Polar Solvation", "Hydrophobic Solvation", "Volume", "VdW Clashes", "VdW Energy",
             "Electrostatics", "Charge", "Hydrogen Bonds", "Cyclic", "Backbone Entropy", "Entropy"]


def classes(v, A):
    """Class mean mutation attributions of mu and log sigma_e (singles), with the class size."""
    m = (v.n_mutated == 1).values
    s = v[m]
    ki = [FI[f] for f in KEY_FEATS]
    out = pd.DataFrame({"n": s.groupby("cls").size()})
    for fam, lab in (("mut_mu", "mu"), ("mut_epistemic", "sig")):
        X = pd.DataFrame(A[fam][m][:, ki], columns=[f"{lab}:{f}" for f in KEY_FEATS])
        X["cls"] = s.cls.values
        out = out.join(X.groupby("cls").mean())
    out.to_csv(ATTR / "classes.csv", float_format="%.4g")


def rule_curves(v, A, DX):
    """Mean attribution to mu and log sigma_e per bin of feature change and burial class (singles): hydrophobicity,
    polar solvation, electrostatics, and net packing (volume + clashes + VdW energy) against the volume change."""
    m = (v.n_mutated == 1).values
    x = v[m].reset_index(drop=True)
    As, Am, D = A["mut_epistemic"][m], A["mut_mu"][m], DX[m]
    rows = []
    for f in ("Hydrophobicity", "Polar Solvation", "Electrostatics"):
        j = FI[f]
        df = pd.DataFrame(dict(x=D[:, j], s=As[:, j], mu=Am[:, j], lab=change_bins(D[:, j], EPS[f]), bur=x.rsa_class))
        g = df.groupby(["bur", "lab"]).agg(n=("s", "size"), dx=("x", "mean"), sig=("s", "mean"), mu=("mu", "mean"))
        rows.append(g[g.n >= MIN_N].reset_index().assign(feature=f))
    iV, iC, iE = FI["Volume"], FI["VdW Clashes"], FI["VdW Energy"]
    df = pd.DataFrame(dict(dx=D[:, iV], lab=change_bins(D[:, iV], EPS["Volume"]), bur=x.rsa_class,
                           mu=Am[:, [iV, iC, iE]].sum(1), sig=As[:, [iV, iC, iE]].sum(1)))
    g = df.groupby(["bur", "lab"]).agg(n=("dx", "size"), dx=("dx", "mean"), mu=("mu", "mean"), sig=("sig", "mean"))
    rows.append(g[g.n >= MIN_N].reset_index().assign(feature="pack"))
    pd.concat(rows)[["feature", "bur", "lab", "n", "dx", "mu", "sig"]].to_csv(ATTR / "rule_curves.csv", index=False,
                                                                             float_format="%.4g")


def variance_shares(v, A):
    """Share of var(mu - mu_null) carried by each feature's mutation attribution, cov(A_f, t)/var(t), singles and
    doubles; 95% protein-bootstrap CI (500 resamples, default_rng(7))."""
    rows = []
    for k, sub in ((1, "singles"), (2, "doubles")):
        m = (v.n_mutated == k).values
        X, t, u = A["mut_mu"][m], (v.pred_mu - v.mu_null).values[m], v.pdb.values[m]

        def shares(Xi, ti):
            Xc, tc = Xi - Xi.mean(0), ti - ti.mean()
            return (Xc * tc[:, None]).sum(0) / (tc * tc).sum()
        pt = shares(X, t)
        rng = np.random.default_rng(7)
        bs = np.array([shares(X[i], t[i]) for i in boot_idx(u, 500, rng)])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        vt = np.var(t, ddof=1)
        for j, f in enumerate(F):
            rows.append(dict(subset=sub, feature=f, var_share=np.cov(X[:, j], t)[0, 1] / vt, share=round(float(pt[j]), 4),
                             ci_lo=round(float(lo[j]), 4), ci_hi=round(float(hi[j]), 4)))
    pd.DataFrame(rows).to_csv(ATTR / "variance_shares.csv", index=False, float_format="%.4g")


def site_share(v):
    """Share of var(g) carried by the site baseline g0, cov(g0, g)/var(g), with 95% protein-bootstrap CIs (500 resamples;
    default_rng(20260924), whose draws in between went to an error-ranking analysis not used in the paper)."""
    rng, out = np.random.default_rng(20260924), {}
    for k, sub in ((1, "singles"), (2, "doubles")):
        x = v[v.n_mutated == k].reset_index(drop=True)
        g, g0 = x.g.values, x.g0.values
        bs = [np.cov(g0[i], g[i], bias=True)[0, 1] / g[i].var() for i in boot_idx(x.pdb, 500, rng)]
        out[sub] = dict(share=r3(np.cov(g0, g, bias=True)[0, 1] / g.var()), ci=ci(bs))
        skip_draws(x.pdb, 7 * 150, rng)
    return out


def sigma_parts(v, A, DX):
    """Site baseline vs mutation part of log sigma_e by burial, class-level sigma_e and g - g0 (Fig. 5E), and the
    within-class link between mu and log sigma_e attributions. Protein bootstrap with 2,000 multinomial draws
    (default_rng(20261002), first block for the burial means, the last for the classes)."""
    rng, N = np.random.default_rng(20261002), {}
    s = v[v.n_mutated == 1].reset_index(drop=True)
    d = v[v.n_mutated == 2].reset_index(drop=True)
    pb = PB(s.pdb, rng)
    for b in BUR:
        p, dd = pb.mean(s.gm.values, (s.rsa_class == b).values)
        N[f"mean g-g0 | {b}"] = dict(mean=r3(p), ci=ci(dd))
        N[f"mean sigma_e | {b}"] = r3(s.intra_epistemic_std[(s.rsa_class == b).values].mean())
    N["rho(g0, |mu|)"] = r3(srho(s.g0, s.pred_mu.abs()))
    N["rho(g-g0, |mu|)"] = r3(srho(s.gm, s.pred_mu.abs()))
    skip_draws(s.pdb, 300, rng)                       # draws of analyses not used in the paper
    PB(d.pdb, rng), PB(d.site, rng)
    skip_draws(d.pdb, 300, rng)
    pb = PB(s.pdb, rng)
    cls = {}
    for c in sorted(s.cls.unique()):
        m = (s.cls == c).values
        pg, dg = pb.mean(s.gm.values, m)
        cls[c] = dict(n=int(m.sum()), sigma_e=r3(s.intra_epistemic_std[m].mean()), mean_gm=r3(pg), mean_gm_ci=ci(dg))
    m = (v.n_mutated == 1).values
    Am, As, D = A["mut_mu"][m], A["mut_epistemic"][m], DX[m]
    wc = {}
    for f in ("VdW Clashes", "Electrostatics", "Hydrogen Bonds"):
        j = FI[f]
        ch = np.abs(D[:, j]) > EPS[f]
        a, b, g = Am[ch, j], As[ch, j], s.cls.values[ch]
        r = [srho(a[g == c], b[g == c]) for c in np.unique(g)
             if (g == c).sum() >= 100 and a[g == c].std() > 1e-6 and b[g == c].std() > 1e-6]
        wc[f] = r3(np.mean(r))
    N["within-class rho(mu attribution, log sigma_e attribution)"] = wc
    return N, cls


def locality(v):
    """Environment attribution per node by distance shell (singles) and the site / > 9 A ratio with a 95% CI (2,000
    multinomial protein draws, default_rng(20261002)); share of the electrostatic attribution in charge-changing variants."""
    rng = np.random.default_rng(20261002)
    m = (v.n_mutated == 1).values
    s = v[m].reset_index(drop=True)
    pb = PB(s.pdb, rng)
    z = np.load(CACHE / MS / "attr_ctx_mu.npz")
    Ms, Ns = z["mass_shell"][m].astype(float), z["n_shell"][m].astype(float)
    pernode = (Ms.sum(0) / Ms.sum()) / Ns.mean(0)
    sS, sF, nS, nF = pb.sums(Ms[:, 0])[0], pb.sums(Ms[:, 3])[0], pb.sums(Ns[:, 0])[0], pb.sums(Ns[:, 3])[0]
    ratio = ((pb.W @ sS) / (pb.W @ nS)) / ((pb.W @ sF) / (pb.W @ nF))
    return dict(env_per_node_share=[r3(x) for x in pernode], env_site_over_periphery=r3(pernode[0] / pernode[3]), ci=ci(ratio))


def burial_shifts(v, A):
    """Driving shift (mean mutation attribution of predicted destabilizing, mu > 1, minus predicted stabilizing, mu < 0)
    per feature, overall and by burial, singles; 95% CIs from 2,000 multinomial protein draws (default_rng(20261002))."""
    m = (v.n_mutated == 1).values
    s = v[m].reset_index(drop=True)
    Am = A["mut_mu"][m]
    pb = PB(s.pdb, np.random.default_rng(20261002))
    stab, dest = (s.pred_mu < 0).values, (s.pred_mu > 1).values
    rows = {}
    for f in F:
        rows[f] = {}
        for b in ("all",) + BUR:
            mb = np.ones(len(s), bool) if b == "all" else (s.rsa_class == b).values
            p1, d1 = pb.mean(Am[:, FI[f]], mb & dest)
            p0, d0 = pb.mean(Am[:, FI[f]], mb & stab)
            lo, hi = ci(d1 - d0)
            rows[f][b] = dict(shift=r3(p1 - p0), lo=lo, hi=hi)
    rows["_counts"] = {b: dict(destabilizing=int(((s.rsa_class == b).values & dest).sum()),
                               stabilizing=int(((s.rsa_class == b).values & stab).sum())) for b in BUR}
    dump(rows, ATTR / "burial_shifts.json")


def tier_means(v, A):
    """Mean mutation attribution among predicted stabilizing (mu < 0) and destabilizing (mu > 1) singles and doubles."""
    out = {}
    for k, sub in ((1, "singles"), (2, "doubles")):
        m = (v.n_mutated == k).values
        mu, Am = v.pred_mu.values[m], A["mut_mu"][m]
        st, de = Am[mu < 0].mean(0), Am[mu > 1].mean(0)
        out[sub] = {f: dict(stabilizing=r3(st[j]), destabilizing=r3(de[j]), shift=r3(de[j] - st[j])) for j, f in enumerate(F)}
    return out


def text_numbers(v, A, DX):
    """Attribution numbers quoted in the Results and Methods that no figure or table prints."""
    N = {}
    s1, s2 = (v.n_mutated == 1).values, (v.n_mutated == 2).values
    s = v[s1].reset_index(drop=True)
    # seed agreement: dataset-level feature importance (mean |attribution|) ranks across members, and per variant
    for k, lab in (("mut_mu", "mu"), ("mut_epistemic", "log sigma_e")):
        z = np.load(CACHE / MS / f"seeds_{k}.npz")
        imp = np.abs(z["F_seed"][:, s1].astype(float)).mean(1)
        r = np.corrcoef(np.array([rankdata(x) for x in imp]))[np.triu_indices(len(imp), 1)]
        N[f"seed agreement, feature importance ranks | {lab}"] = r3(r.mean())
        N[f"seed agreement, per-variant median | {lab}"] = r3(np.median(z["rank_feat"][s1]))
    # electrostatics: share of |attribution| in charge-changing variants
    ch = s.wt1.map(lambda x: CHARGE.get(x, 0)).values != s.mt1.map(lambda x: CHARGE.get(x, 0)).values
    ae = np.abs(A["mut_mu"][s1][:, FI["Electrostatics"]])
    N["electrostatics: share of |attribution| in charge-changing singles"] = r3(ae[ch].sum() / ae.sum())
    # polar solvation when a charge is introduced, by burial (class means)
    ps = pd.Series(A["mut_mu"][s1][:, FI["Polar Solvation"]])
    ci_ = (s.cls == "charge introduced").values
    N["polar solvation attribution, charge introduced | core"] = r3(ps[ci_ & (s.rsa_class == "core").values].mean())
    N["polar solvation attribution, charge introduced | surface"] = r3(ps[ci_ & (s.rsa_class == "surface").values].mean())
    # g vs log sigma_e, median |mu_null|, completeness
    for k, m in (("singles", s1), ("doubles", s2)):
        x = v[m]
        N[f"rho(g, log sigma_e) | {k}"] = r3(srho(x.g, x.intra_epistemic_std))
        N[f"median |mu_null| | {k}"] = r3(x.mu_null.abs().median())
    for c, lab in (("completeness_err_mut_mu", "mu"), ("completeness_err_mut_epistemic", "log sigma_e")):
        e = v[c].abs()
        N[f"completeness error, 99th percentile | {lab}"] = float(f"{e.quantile(0.99):.2g}")
        N[f"completeness error, max | {lab}"] = float(f"{e.max():.2g}")
    # attribution-based error detection in the high-sigma_e quarter (AUC gain over sigma_e, mu, RSA, g0, g - g0)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    x = s.assign(stratum=s.cls + "|" + s.rsa_class)
    e = x.abs_err.values
    hi = (x.groupby("pdb").intra_epistemic_std.rank(pct=True) > 0.75).values
    lab = np.select([e > 1.0, e < 0.5], [1, 0], -1)
    sel = hi & (lab >= 0)
    h, y = x[sel], lab[sel]
    base = np.column_stack([np.log(h.intra_epistemic_std), h.pred_mu, h.rsa_mean, h.g0, h.gm])
    oh = pd.get_dummies(h.stratum).values.astype(float)
    auc = {}
    for nm, X in (("baseline", base), ("with attributions", np.column_stack([base, oh, A["mut_epistemic"][s1][sel],
                                                                            A["ctx_epistemic"][s1][sel]]))):
        p = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=5).split(X, y, h.pdb.values):
            p[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        auc[nm] = r3(roc_auc_score(y, p))
    N["error detection AUC, high-sigma_e singles"] = dict(auc, delta=r3(auc["with attributions"] - auc["baseline"]))
    N["predicted-tier mean attributions"] = tier_means(v, A)
    return N


def protein_tables():
    """Per protein (>= 15 variants): Pearson r, MAE, mean sigma_e (sets with >= 8 such proteins), and the flagging
    correlation per minimum-variant threshold (Table S4)."""
    tabs, thr = [], {}
    for ds, label in DATASETS.items():
        v = pd.read_csv(CACHE / ds / "variants.csv")
        for k, sub in ((1, "singles"), (2, "doubles")):
            s = v[v.n_mutated == k]
            if not len(s):
                continue
            name = f"{label} {sub}"
            rows = [dict(pdb=p, n=len(g), r=pearsonr(g.pred_mu, g.true_ddg)[0], mae=g.abs_err.mean(),
                         true_sd=g.true_ddg.std(), sigma_intra=g.intra_epistemic_std.mean())
                    for p, g in s.groupby("pdb") if len(g) >= 15 and g.true_ddg.std() != 0 and g.pred_mu.std() != 0]
            if len(rows) >= 8:
                tabs.append(pd.DataFrame(rows).assign(set=name))
            ser = []
            for nmin in (5, 10, 15, 20, 30):
                t = pd.DataFrame([dict(r=pearsonr(g.pred_mu, g.true_ddg)[0], sig=g.intra_epistemic_std.mean())
                                  for p, g in s.groupby("pdb") if len(g) >= nmin and g.true_ddg.std() > 0])
                if len(t) < 4:
                    ser.append(dict(nmin=nmin, n_prot=len(t)))
                    continue
                r, p = pearsonr(t.sig, t.r)
                ser.append(dict(nmin=nmin, n_prot=len(t), pearson=round(r, 3), p=round(p, 4)))
            thr[name] = ser
    pd.concat(tabs, ignore_index=True).to_csv(INTER / "per_protein_N15.csv", index=False, float_format="%.4g")
    dump(thr, ATTR / "protein_thresholds.json")


def positional_g0():
    """Per protein: Spearman rho across positions of the per-position MAE with mean sigma_e, g0 and g - g0 (singles)."""
    f = _h5(MS)
    h = pd.DataFrame(dict(pdb=f["mutation/pdb"][:].astype(str), mutation=f["mutation/mutation"][:].astype(str),
                          n=f["mutation/n_mutated"][:], true=f["mutation/true_ddg"][:], mu=f["prediction/pred_mu"][:],
                          se=f["prediction/intra_epistemic_std"][:], g0=f["ig/f0_mut_epistemic"][:],
                          g=f["ig/f_mut_epistemic"][:]))
    h = h[h.n == 1].copy()
    h["pos"] = h.mutation.map(lambda s: ast.literal_eval(s)[0][2])
    h["ae"], h["gm"] = (h.true - h.mu).abs(), h.g - h.g0
    P = h.groupby(["pdb", "pos"]).agg(mae=("ae", "mean"), se=("se", "mean"), g0=("g0", "mean"), gm=("gm", "mean")).reset_index()
    pd.DataFrame([dict(pdb=p.replace(".pdb", ""), npos=len(g), rho_sigma=spearmanr(g.se, g.mae)[0],
                       rho_g0=spearmanr(g.g0, g.mae)[0], rho_gm=spearmanr(g.gm, g.mae)[0]) for p, g in P.groupby("pdb")]
                 ).to_csv(INTER / "positional_g0_vs_mae.csv", index=False)


def fig1_ig():
    """Per-node mutation IG of mu and log sigma_e (member mean), node residues and IG scalars of the 2K5H L40X variants."""
    f = _h5(MS)
    pdb, mut, nm = f["mutation/pdb"][:].astype(str), f["mutation/mutation"][:].astype(str), f["mutation/n_mutated"][:]
    idx = [i for i in np.where((pdb == "2K5H.pdb") & (nm == 1))[0] if ast.literal_eval(mut[i])[0][2] == 40]
    no = f["mutation/node_offset"][:]
    out = dict(feature_names=np.array(json.loads(f["meta"].attrs["feature_names"])), mutation=mut[idx],
               true_ddg=f["mutation/true_ddg"][idx])
    for k in ["pred_mu", "intra_epistemic_std"]:
        out[k] = f["prediction/" + k][idx]
    for t in ["mu", "epistemic"]:
        for s in ["f", "f0", "completeness_err"]:
            out[f"{s}_mut_{t}"] = f[f"ig/{s}_mut_{t}"][idx]
    for j, i in enumerate(idx):
        r = slice(no[i], no[i + 1])
        out[f"v{j}_res_id"] = f["node/res_id"][r]
        out[f"v{j}_attr_mu"] = f["node/signed_attr_mu"][r]
        out[f"v{j}_attr_sig"] = f["node/signed_attr_epistemic"][r]
    np.savez_compressed(INTER / "2k5h_pos40_ig.npz", **out)


def main():
    if os.environ.get("SKIP_EXTRACT") != "1":
        build_cache()
    v, A, DX = load_ms()
    epistasis(v)
    classes(v, A)
    rule_curves(v, A, DX)
    variance_shares(v, A)
    burial_shifts(v, A)
    protein_tables()
    N = {"site share of var(log sigma_e)": site_share(v)}
    parts, cls = sigma_parts(v, A, DX)
    N.update(parts)
    N["class sigma"] = cls
    N["environment locality"] = locality(v)
    N.update(text_numbers(v, A, DX))
    dump(N, ATTR / "numbers.json")
    if os.environ.get("SKIP_EXTRACT") != "1" or not (INTER / "2k5h_pos40_ig.npz").exists():
        positional_g0()
        fig1_ig()
    print("attribution outputs in", ATTR)


if __name__ == "__main__":
    main()
