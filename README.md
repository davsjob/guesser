# GUESSER

**G**raph network for **U**ncertainty-aware, **E**xplainable **S**tability **S**hifts from
**E**vidential **R**egression.

GUESSER predicts how single and double mutations change protein stability (ΔΔG), gives every
prediction its own uncertainty, and explains both with integrated gradients that map back onto
the structure. This repository holds the code, the eight trained ensemble members, a command-line
tool, a quickstart notebook, and the analysis behind every figure and table of the paper:

> D. Sjöberg, L. Koenekoop, J. Åqvist, H. Gutiérrez-de-Terán. *Biophysically grounded
> uncertainty and attribution for mutational protein stability.*

Sign convention: ΔΔG > 0 is destabilizing (kcal mol⁻¹).

## Install

```bash
conda env create -f environment.yml    # Python 3.10 and the package versions used for the paper
conda activate guesser
```

or `pip install -e .` in an existing environment (Python ≥ 3.10, torch ≥ 2.4, torch-geometric ≥ 2.6).

Predicting from a PDB file needs [MadraX](https://bitbucket.org/grogdrinker/madrax) (Apache 2.0).
Install the version that built the paper's graphs (MadraX 0.0.5, commit `bd247bd`, Python 3.10,
any OS) with

```bash
pip install -e ".[structures]"
```

## Predict

```bash
# your structure and mutations; A:L45F+A:G50A is one double mutant
guesser predict --pdb my_protein.pdb --mutations A:L45F A:G50A A:L45F+A:G50A --out preds.csv

# a mutation list over several structures (columns pdb, mutation, optional chain and ddg;
# see examples/mutations.csv); with measured ddg it also reports r, ρ and RMSE
guesser predict --csv mutations.csv --pdb-dir structures/ --out preds.csv

# graph pairs that are already built, e.g. the bundled examples (no MadraX needed)
guesser predict --graphs examples/example_graphs.pt --out preds.csv
```

The main output columns:

| column | meaning |
| --- | --- |
| `pred_ddg` | μ, the ensemble prediction (kcal mol⁻¹) |
| `calibrated_std` | s*·σ_e, the calibrated uncertainty: the prediction is N(μ, (s*σ_e)²), s* = 1.71 |
| `intra_epistemic_std` | σ_e, the epistemic uncertainty before calibration |
| `aleatoric_std` | σ_a, the aleatoric uncertainty |
| `inv_phi` | 1/Φ, the inverse total evidence (unitless; for ranking only) |
| `pred_phys`, `pred_base`, `pred_epi` | the physics, global and epistasis parts of μ (`pred_epi` is 0 for single mutants) |
| `inter_epistemic_std`, `epistemic_std`, `total_std` | the spread of μ between members, and its combinations with σ_e and σ_a |

`--member-dir` also writes one file per ensemble member with the raw evidential parameters.
[`notebooks/quickstart.ipynb`](notebooks/quickstart.ipynb) walks through a prediction, its
uncertainty and the explanation of a double mutant, and runs on a CPU in about a minute.

```python
import torch
from guesser.inference import predict
ens = predict(torch.load("examples/example_graphs.pt", weights_only=False))   # the eight members in weights/
```

## How it works

* **Local graphs.** Residues with an atom within 9 Å of a mutated residue's Cα are the nodes;
  residues whose Cα atoms are within 9 Å are joined by edges carrying distance and side-chain
  orientation. Each node has 23 features: 11 amino-acid descriptors, SASA and 11 MadraX energy
  terms. Wild-type and mutant graphs share the topology and differ only in node features.
* **One graph encoder.** For each residue the wild-type features and the mutation-induced changes
  (MT − WT) are concatenated and passed once through four GATv2 layers with residual connections.
  A global head, an epistasis head (active for two or more mutations) and a linear physics prior on
  the summed MadraX energy changes give μ = γ_base + γ_epi + γ_phys.
* **Evidential uncertainty.** Each member predicts Normal-Inverse-Gamma parameters (γ, ν, α, β).
  Over the eight members, σ_e = √(mean β/(ν(α−1))) and σ_a = √(mean β/(α−1)); σ_e is calibrated
  with one factor fitted on the MegaScale validation set.
* **Integrated gradients.** The mutation attribution integrates the mutation-induced feature
  changes from a null mutation; the environment attribution integrates the wild-type features from
  the graph mean. Both are computed for μ and log σ_e, per residue and feature.

## Reproducing the paper

Every number, figure and table of the paper can be regenerated from this repository and the data
deposit on Zenodo (DOI: TODO). [REPRODUCIBILITY.md](REPRODUCIBILITY.md) lists what the paper used,
the checks we ran before release, and the exact training commands.

**1. Figures and tables from the released predictions.** Download the data deposit, unzip it
into one folder, and run

```bash
GUESSER_DATA=/path/to/data bash analysis/run_all.sh
```

(about 1 h on a laptop). The paper's items are written to `results/paper/` under their paper
names (Figure_1 … Figure_5, Extended_Data_Figure_1 … 6, Table_1, Supplementary_Table_S3/S5/S6).
The script behind each item:

| paper | script in `analysis/` |
| --- | --- |
| Fig. 1 | `figures/fig1_build.py` |
| Fig. 2 | `figures/fig2_accuracy_epistasis.py` |
| Fig. 3 | `figures/fig3_calibration_rejection.py` |
| Fig. 4 | `figures/fig4_variant_protein_position.py` |
| Fig. 5 | `figures/fig5_rules.py` |
| Extended Data Figs. 1–6 | `figures/ed_fig1_additivity.py` … `figures/ed_fig6_doubles_packing_locality.py` |
| Table 1, Supplementary Table S3 | `tables/table1_benchmarks.py` |
| Supplementary Table S4 | `attribution/protein_flagging_intra_thresholds.py` |
| Supplementary Table S5, Extended Data Fig. 2 numbers | `tables/ablation_table.py` |
| Supplementary Table S6 | `tables/table_s6_uq_measures.py` |
| Supplementary Table S7 | `audits/verify_attribution_section/part_e_table23.py` |

Supplementary Tables S1 and S2 are the defaults of `guesser train` (`guesser/training.py`) and
the feature definitions (`guesser/features.py`). [analysis/README.md](analysis/README.md)
describes each analysis and its inputs.

**2. Retraining from the structures.** With MadraX installed (`.[structures]`):

```bash
D=$GUESSER_DATA/inputs

# graph pairs (a sharded cluster version is scripts/slurm/build_graphs.sbatch)
guesser build-graphs --table $D/megascale_train/Megascale-S-train.xlsx $D/megascale_train/Megascale-D-train.xlsx \
    --pdb-dir $D/megascale_pdb --out graphs/megascale_train.pt
guesser build-graphs --table $D/megascale_val/Megascale-S-val.xlsx $D/megascale_val/Megascale-D-val.xlsx \
    --pdb-dir $D/megascale_pdb --out graphs/megascale_val.pt
guesser build-graphs --table $D/s669/s669_final.xlsx --pdb-dir $D/s669/pdb --out graphs/s669.pt
# ... the same for the other benchmarks in inputs/

# one ensemble member, in the training order of the released members
# (scripts/slurm/train_ensemble.sbatch trains seeds 42-49)
guesser train --train graphs/megascale_train.pt --val graphs/megascale_val.pt \
    --order training/megascale_train_order.csv --seed 42 --out-dir runs/ --name guesser_S42

# per-member prediction files in the layout the analysis reads
python scripts/predict_benchmarks.py --out my_data/predictions --weights runs/guesser_S4*_best_weights.pt \
    s669=graphs/s669.pt     # and mega_test=..., ssym=..., etc.

# integrated-gradients explanations: one run per member, then merge
guesser explain --dataset graphs/s669.pt --weight_file runs/guesser_S42_best_weights.pt --seed 42 \
    --pdb_dirs $D/s669/pdb --out_prefix explain/s669_S42
guesser merge-explanations --seed_files "explain/s669_S*_raw_data.pt" --out_prefix explain/s669 --save_h5
```

The ablations of Supplementary Table S5 change one option each (seeds 42–45):
`--mutation_type single`, `--feature_set madrax_only`, `--feature_set no_madrax`,
`--use_physics false`, `--use_epistasis false`, `--edl_lambda_reg 0.01 | 0.1 | 1.0`, and graphs
built with `--radius 7 | 11 | 13 | 15`.

A retrained member matches the released one to within seed-to-seed variation (GPU training is not
bit-exact); on a CPU with one thread, training is deterministic. See REPRODUCIBILITY.md.

## Repository layout

```
guesser/      the package: model, graph building, training, inference, integrated gradients, CLI
weights/      guesser_S42.pt … guesser_S49.pt, the eight released ensemble members
training/     the training order of the released members
examples/     41 bundled graph pairs with reference outputs, an example mutation list
notebooks/    quickstart.ipynb
analysis/     the figures and tables of the paper (run_all.sh)
scripts/      data-deposit export, benchmark prediction files, SLURM examples
docs/         the cluster environment of the paper's runs
tests/        pytest suite
```

## Citation and license

Please cite the paper above (see `CITATION.cff`). The code is under the MIT license (`LICENSE`);
MadraX is a separate dependency under Apache 2.0. The training and benchmark data in the deposit
(MegaScale, FireProt-HF, SSYM, S669, PTMUL-D, ProteinGym deep mutational scans) belong to their
original authors; please also cite them when you use the data.
