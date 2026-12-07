"""Where the figure scripts read and write. Built on ../paths.py (GUESSER_DATA, GUESSER_RESULTS).

    ROOT    results/figures/              main figures (fig1_overview ... fig5_rules), fig1_components/
    ED      results/figures/extended_data/  Extended Data figures
    DATA    results/figures/data/         intermediate tables and key numbers of the figures
    PARTS   results/figures/parts/        structure renders (PyMOL), or the copies in assets/ when PyMOL is missing
    A3      results/attribution/          attribution tables (attribution/analyses.py and the deep dives)
    AUD     results/audits/               audit outputs (selective prediction, attribution checks)
    CACHE   results/cache/                per-variant arrays from the explanation files (attribution/extract.py)
    ASSETS  analysis/figures/assets/      fixed inputs: Fig. 1 template-graph geometry and fallback renders
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paths import ATTRIBUTION_OUT, AUDITS_OUT, CACHE_DIR, EXPL_DIR, FIGURES_OUT, PRED_DIR, REF_DIR  # noqa: E402

ROOT = str(FIGURES_OUT)
DATA = ROOT + "/data/"
PARTS = ROOT + "/parts/"
ED = ROOT + "/extended_data"
A3 = str(ATTRIBUTION_OUT) + "/"
AUD = str(AUDITS_OUT) + "/"
CACHE = str(CACHE_DIR) + "/"
PRED = str(PRED_DIR)
ASSETS = HERE + "/assets/"
H5_MEGASCALE = str(EXPL_DIR / "megascale_test_explanations.h5")
PDB_2K5H = str(REF_DIR / "pdb_checks" / "2k5h.pdb")
S_STAR = 1.708            # sigma_e scale factor fitted on MegaScale-val singles

for _d in (DATA, PARTS, ED, ROOT + "/fig1_components"):
    os.makedirs(_d, exist_ok=True)


def __getattr__(name):     # FEATURES on demand, so scripts that do not need it do not import the attribution config
    if name == "FEATURES":
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "attribution"))
        import config
        return list(config.FEATURES)
    raise AttributeError(name)
