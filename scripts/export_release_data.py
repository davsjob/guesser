#!/usr/bin/env python
"""
Assemble the data folder that the analysis code (and the Zenodo deposit) uses, from the
research folders of the paper's runs. Run once by the authors; users download the result.

    python scripts/export_release_data.py --preds clean_hero_preds --expl explanations_v2_clean_hero \
        --singles megascale_singles_lookup.json --pdb_meta pdb_metadata_cache.json \
        --megascale_pdb Megascale/pdb --inputs mut_gnn --ablation_runs mut_gnn/ablations/runs \
        [--graphs mut_gnn/ablations/graphs_clean/r9] --out data [--link]

Layout written (GUESSER_DATA):
    predictions/<dataset>_predictions_S<seed>.csv   per-member predictions, Forward + Reverse rows
    explanations/<dataset>_explanations.h5          ensemble IG explanations (+ _summary.csv)
    reference/megascale_singles_lookup.json         measured single-mutant ddG (non-additivity)
    reference/pdb_metadata_cache.json               experimental method / resolution per PDB
    reference/pdb_checks/{1pse,1tuc,2k5h}.pdb       wwPDB entries for the DSSP check and the 2K5H render
    pdb/megascale/*.pdb                              MegaScale structures (distances, DSSP, pLDDT)
    inputs/<dataset>/<table> + inputs/<dataset>/pdb/  mutation tables and the exact structure files the graphs
                                                     were built from (INPUTS below; MegaScale: inputs/megascale_pdb/)
    ablations/<config>/<dataset>_predictions_S<seed>.csv   Table S5 / Extended Data Fig. 2 runs (13 configs, seeds 42-45)
    training_logs/guesser_S<seed>_{train.log,epoch_log.csv}  the eight released members
    graphs/<dataset>_r9.pt                           (optional) the graph pairs used for training and evaluation;
                                                     retraining from them skips MadraX
--link makes symlinks instead of copies (for a local check). A source that does not exist is reported on stderr and
skipped; the script then exits with status 1, unless --allow-missing is given. Colons in structure file names (73
MegaScale designs such as EA:run1_0131_0001.pdb) are written as underscores (EA_run1_0131_0001.pdb), the spelling of the
cluster inputs; no mutation table or prediction file refers to these structures.
"""
import argparse
import glob
import os
import re
import shutil
import sys

# dataset: (tables, structure folder), relative to the cluster project root (as in its scripts/build_radius_graphs.py)
MS = "spreadsheets/thermompnn_data/Megascale-{}-{}.xlsx"
INPUTS = {
    "megascale_train": ([MS.format("S", "train"), MS.format("D", "train")], "pdb"),
    "megascale_val": ([MS.format("S", "val"), MS.format("D", "val")], "pdb"),
    "megascale_test": ([MS.format("S", "test"), MS.format("D", "test")], "pdb"),
    "ssym": (["ssym/ssym_fwd.xlsx"], "ssym/ssym_pdbs"),
    "ssym_rev": (["ssym/Ssym_reverse.csv"], "ssym/ssym_rev_pdbs"),
    "s669": (["data/benchmark/s669_final.xlsx"], "data/benchmark/s669_pdbs"),
    "fireprot_hf": (["fireprot_HF/patched_fireprot_HF_final.xlsx"], "fireprot_HF/pdbs"),
    "ptmul_d": (["ptmul_d/PTMUL-D.xlsx"], "ptmul_d/pdb"),
}
for _uid in ("GFP_AEQVI", "D7PM05_CLYGR", "Q6WV12_9MAXI", "Q8WTC7_9CNID", "HIS7_YEAST", "RASK_HUMAN"):
    INPUTS["dms_" + _uid] = ([f"data/double_dms/DMS/formatted/{_uid}.csv"], "data/double_dms/DMS/pdb")
# graph caches inside a cluster data view (ablations/graphs_clean/r9/), as written by scripts/merge_radius_graphs.py
GRAPHS = {"megascale_train": "train_physchem_v1.pt", "megascale_val": "val_physchem_v1.pt",
          "megascale_test": "test_physchem_v1.pt", "ssym": "ssym/ssym_cache_physchem_v1.pt",
          "ssym_rev": "ssym/ssym_rev_cache_physchem_v1.pt", "s669": "benchmark/s669_cache_physchem_v1.pt",
          "fireprot_hf": "fireprot_HF/fp_hf_cache_physchem_v1.pt", "ptmul_d": "ptmul_d/ptmul_cache_physchem_v1.pt"}
for _uid in ("GFP_AEQVI", "D7PM05_CLYGR", "Q6WV12_9MAXI", "Q8WTC7_9CNID", "HIS7_YEAST", "RASK_HUMAN"):
    GRAPHS["dms_" + _uid] = f"double_dms/DMS/{_uid}_cache_physchem_v1.pt"
# ablation run folders (cluster ablations/runs/<name>) -> names used by analysis/tables/ablation_table.py
ABLATIONS = {"clean_hero": "full", **{f"clean_{n}": n for n in (
    "no_madrax", "singles_only", "madrax_only", "no_physics", "no_epistasis", "edl_0.01", "edl_0.1", "edl_1.0",
    "radius_7", "radius_11", "radius_13", "radius_15")}}


MISSING = []


def pdb_name(path):
    """Release name of a structure file: ':' is not allowed on Windows or in some zip tools."""
    return os.path.basename(path).replace(":", "_")


def put(src, dst, link):
    if not os.path.exists(src):
        print(f"WARNING: missing {src}", file=sys.stderr)
        MISSING.append(src)
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    if link:
        os.symlink(os.path.abspath(src), dst)
    else:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True, help="folder with seed_<S>/preds/<ds>_predictions_<tag>_S<S>.csv")
    ap.add_argument("--expl", required=True, help="folder with s_std_a_<ds>_raw_data.h5 and _summary.csv")
    ap.add_argument("--singles", required=True)
    ap.add_argument("--pdb_meta", required=True)
    ap.add_argument("--megascale_pdb", required=True)
    ap.add_argument("--pdb_checks", nargs="+", default=[], help="wwPDB files with HELIX/SHEET records (1pse, 1tuc, 2k5h)")
    ap.add_argument("--inputs", help="cluster project root holding the tables and structures in INPUTS")
    ap.add_argument("--ablation_runs", help="cluster ablations/runs folder (ablation predictions, training logs)")
    ap.add_argument("--graphs", help="cluster data view with the r = 9 A graph caches (ablations/graphs_clean/r9)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--link", action="store_true")
    ap.add_argument("--allow-missing", action="store_true", help="exit 0 even if some sources do not exist")
    a = ap.parse_args()

    n = 0
    for f in sorted(glob.glob(os.path.join(a.preds, "seed_*", "preds", "*_predictions_*_S*.csv"))):
        m = re.match(r"(.+)_predictions_.+_S(\d+)\.csv$", os.path.basename(f))
        put(f, os.path.join(a.out, "predictions", f"{m.group(1)}_predictions_S{m.group(2)}.csv"), a.link); n += 1
    print(f"{n} prediction files")
    for f in sorted(glob.glob(os.path.join(a.expl, "s_std_a_*_raw_data.h5"))):
        ds = os.path.basename(f)[len("s_std_a_"):-len("_raw_data.h5")]
        put(f, os.path.join(a.out, "explanations", f"{ds}_explanations.h5"), a.link)
        s = f.replace("_raw_data.h5", "_summary.csv")
        if os.path.exists(s):
            put(s, os.path.join(a.out, "explanations", f"{ds}_explanations_summary.csv"), a.link)
        print("explanations:", ds)
    put(a.singles, os.path.join(a.out, "reference", "megascale_singles_lookup.json"), a.link)
    put(a.pdb_meta, os.path.join(a.out, "reference", "pdb_metadata_cache.json"), a.link)
    pdbs = sorted(glob.glob(os.path.join(a.megascale_pdb, "*.pdb")))
    for p in pdbs:
        put(p, os.path.join(a.out, "pdb", "megascale", pdb_name(p)), a.link)
    print(f"{len(pdbs)} MegaScale PDBs")
    for p in a.pdb_checks:
        put(p, os.path.join(a.out, "reference", "pdb_checks", pdb_name(p).lower()), a.link)

    if a.inputs:
        for ds, (tables, pdb_dir) in INPUTS.items():
            for t in tables:
                put(os.path.join(a.inputs, t), os.path.join(a.out, "inputs", ds, os.path.basename(t)), a.link)
            dst = os.path.join(a.out, "inputs", "megascale_pdb" if pdb_dir == "pdb" else os.path.join(ds, "pdb"))
            files = sorted(f for f in glob.glob(os.path.join(a.inputs, pdb_dir, "*")) if f.endswith(".pdb"))
            for f in files:
                if not os.path.lexists(os.path.join(dst, pdb_name(f))):
                    put(f, os.path.join(dst, pdb_name(f)), a.link)
            print(f"inputs {ds}: {len(tables)} table(s), {len(files)} structures")
    if a.ablation_runs:
        for run, name in ABLATIONS.items():
            for f in sorted(glob.glob(os.path.join(a.ablation_runs, run, "seed_4[2-5]", "preds", "*_predictions_*_S*.csv"))):
                m = re.match(r"(mega_test|fireprot_hf|ptmul_d|ssym|ssym_rev|s669)_predictions_.+_S(\d+)\.csv$", os.path.basename(f))
                if m:
                    put(f, os.path.join(a.out, "ablations", name, f"{m.group(1)}_predictions_S{m.group(2)}.csv"), a.link)
        for seed_dir in sorted(glob.glob(os.path.join(a.ablation_runs, "clean_hero", "seed_*"))):
            s = seed_dir.rsplit("_", 1)[1]
            put(os.path.join(seed_dir, "train.log"), os.path.join(a.out, "training_logs", f"guesser_S{s}_train.log"), a.link)
            for f in glob.glob(os.path.join(seed_dir, "*_epoch_log.csv")):
                put(f, os.path.join(a.out, "training_logs", f"guesser_S{s}_epoch_log.csv"), a.link)
        print("ablation predictions and training logs")
    if a.graphs:
        for ds, rel in GRAPHS.items():
            f = os.path.join(a.graphs, rel)
            if os.path.exists(f):
                put(f, os.path.join(a.out, "graphs", f"{ds}_r9.pt"), a.link)
            else:
                print(f"WARNING: no graph cache {f}")
        print("graph caches")
    print(f"{len(MISSING)} missing source file(s)")
    if MISSING and not a.allow_missing:
        sys.exit(1)

if __name__ == "__main__":
    main()
