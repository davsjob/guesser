#!/usr/bin/env python
"""
Per-member prediction files in the data-folder layout the analysis reads
(predictions/<dataset>_predictions_S<seed>.csv: Forward then Reverse rows, the columns of the paper's files),
from graph caches and a set of members (default: the released ones).

    python scripts/predict_benchmarks.py --out data/predictions \\
        mega_test=graphs/megascale_test_r9.pt mega_val=graphs/megascale_val_r9.pt \\
        s669=graphs/s669_r9.pt ssym=graphs/ssym_r9.pt ssym_rev=graphs/ssym_rev_r9.pt \\
        fireprot_hf=graphs/fireprot_hf_r9.pt ptmul_d=graphs/ptmul_d_r9.pt \\
        dms_avgfp=graphs/dms_GFP_AEQVI_r9.pt ...       [--weights runs/guesser_S4*_best_weights.pt]

The analysis expects these dataset names: mega_test, mega_val, s669, ssym, ssym_rev, fireprot_hf, ptmul_d and
dms_{avgfp,cgregfp,pplugfp2,amacgfp,his3,kras}. tests/test_reproduce_release.py checks, on 41 bundled graph pairs,
that the released members reproduce the paper's per-member outputs to 1e-4.
"""
import argparse
import os
import re

import torch

from guesser.inference import predict_member, released_weights
from guesser.model import load_model

COLS = ["pdb", "mutation", "ddg", "direction", "pred_ddg", "true_ddg", "v", "alpha", "beta", "pred_epi", "pred_phys",
        "pred_base", "num_muts", "uncert_epistemic", "uncert_aleatoric", "uncert_total", "error"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="+", help="name=graphs.pt")
    ap.add_argument("--weights", nargs="+", default=None, help="checkpoints named ..._S<seed>... (default: weights/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args()
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    weights = a.weights or released_weights()
    os.makedirs(a.out, exist_ok=True)
    for spec in a.sets:
        name, path = spec.split("=", 1)
        graphs = torch.load(path, weights_only=False)
        node_dim = graphs[0]["graph_pair"][0].x.shape[1]
        for w in weights:
            seed = re.search(r"_S(\d+)", os.path.basename(w)).group(1)
            df = predict_member(load_model(w, node_features=node_dim, device=device), graphs, device, a.batch_size)
            df["error"] = df["pred_ddg"] - df["true_ddg"]   # signed, as in the paper's files
            out = os.path.join(a.out, f"{name}_predictions_S{seed}.csv")
            df[COLS].to_csv(out, index=False)
        print(f"{name}: {len(graphs)} variants x {len(weights)} members -> {a.out}")


if __name__ == "__main__":
    main()
