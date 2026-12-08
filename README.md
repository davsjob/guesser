# GUESSER

**G**raph network for **U**ncertainty-aware, **E**xplainable **S**tability **S**hifts from
**E**vidential **R**egression.

GUESSER predicts the change in protein stability (ΔΔG) caused by single and double mutations,
together with an uncertainty for each prediction, from interpretable physicochemical and
energetic descriptors of the local protein structure. The uncertainty and the prediction are
both explained with integrated gradients and can be mapped back onto the structure.

This repository has the code, the eight trained ensemble members, a CLI, a quickstart
notebook, and the analysis code behind the figures and tables of the paper:

> D. Sjöberg, L. Koenekoop, J. Åqvist, H. Gutiérrez-de-Terán. *Biophysically grounded
> uncertainty and attribution for mutational protein stability.*

Sign convention: ΔΔG > 0 is destabilizing (kcal mol⁻¹).

## How it works

* **Local graphs.** Residues with atoms within 9 Å of the Cα of a mutated residue form the
  graph; residues whose Cα atoms are within 9 Å are connected by edges carrying distance and
  side-chain orientation. Each node has 23 features: 11 amino-acid descriptors, SASA and 11
  MadraX energy terms (node-feature table in the Supplementary Information). Wild-type and mutant graphs share the topology and differ
  only in node features. Double mutants with overlapping neighbourhoods form one graph;
  distant ones form two disconnected components.
* **Graph encoder.** For each residue, the wild-type features and the mutation-induced
  changes (MT − WT) are concatenated and encoded in one pass by four graph attention (GATv2)
  layers with residual connections. The resulting representation feeds a global head and a
  multi-mutation (epistasis) head, active only for two or more mutations, and the summed
  MadraX energy differences feed a linear physics prior: μ = γ_base + γ_epi + γ_phys.
* **Evidential regression.** The evidential head predicts the Normal-Inverse-Gamma parameters
  (γ, ν, α, β). Over the eight ensemble members, the prediction is μ = mean(γ), the epistemic
  uncertainty is σ_e = √(mean β/(ν(α−1))), the aleatoric uncertainty is
  σ_a = √(mean β/(α−1)), and 1/Φ = mean 1/(2ν+α) is the inverse total evidence. σ_e is
  calibrated with one scale factor fitted on the MegaScale validation set, s* = 1.71.
* **Integrated gradients.** The *mutation attribution* integrates the mutation-induced
  feature changes from a null mutation, with the wild-type environment fixed; the
  *environment attribution* integrates the wild-type features from the graph mean. Both are
  computed for μ and log σ_e, per residue and per feature, and averaged over the ensemble.

## Install

```bash
conda env create -f environment.yml   # Python 3.10 and the versions used for the paper
conda activate guesser
```

Or `pip install -e .` in an existing environment (torch ≥ 2.4, torch-geometric ≥ 2.6).

Building graphs from PDB files needs [MadraX](https://bitbucket.org/grogdrinker/madrax) (Apache 2.0).
The paper's graphs were built with MadraX 0.0.5, commit `bd247bd`, which runs on any OS with
Python 3.10:

```bash
pip install -e ".[structures]"     # = madrax @ git+https://bitbucket.org/grogdrinker/madrax.git@bd247bdabd26c68c578c6da18b5c939e6bf847bf
```

See "Building graphs" below for how MadraX is called and for our faster fork.

## Quickstart

```bash
# Ensemble prediction on the bundled example graphs
guesser predict --graphs examples/example_graphs.pt --out preds.csv

# Your own structure and mutations; A:L45F+A:G50A is one double mutant
guesser predict --pdb my_protein.pdb --mutations A:L45F A:G50A A:L45F+A:G50A --out preds.csv

# A mutation list over several structures (columns pdb, mutation, optional chain and ddg;
# see examples/mutations.csv); with measured ddg it also reports r, ρ and RMSE
guesser predict --csv mutations.csv --pdb-dir structures/ --out preds.csv
```

[`notebooks/quickstart.ipynb`](notebooks/quickstart.ipynb) shows ensemble prediction,
uncertainty and an integrated-gradients explanation of a double mutant, and runs on a CPU in
about a minute. From Python:

```python
import torch
from guesser.inference import predict
graphs = torch.load("examples/example_graphs.pt", weights_only=False)
ens = predict(graphs)            # the eight members in weights/
```

### Output columns

| column | meaning |
| --- | --- |
| `pred_ddg` | μ, the ensemble mean prediction (kcal mol⁻¹) |
| `pred_phys`, `pred_base`, `pred_epi` | γ_phys, γ_base, γ_epi (γ_epi is exactly 0 for single mutants) |
| `intra_epistemic_std` | σ_e, the epistemic uncertainty |
| `calibrated_std` | s*·σ_e with s* = 1.71; the predictive distribution is N(μ, (s*σ_e)²) |
| `aleatoric_std` | σ_a, the aleatoric uncertainty |
| `inv_phi` | 1/Φ, the inverse total evidence (unitless; for ranking only) |
| `inter_epistemic_std`, `epistemic_std`, `total_std` | spread of μ between members, and its combinations with σ_e and σ_a |

`--member-dir` also writes one file per ensemble member with the forward and reverse
predictions and the raw (ν, α, β).

## Building graphs

`guesser build-graphs` turns a mutation table (columns `pdb`, `mut_list`, `ddg`) and a folder of
structures into graph pairs. MadraX is called once per structure for the wild type and once per
variant for the mutant (side chains placed by `madrax.mutate` from a fixed template, no
repacking), so every feature depends only on the structure and the variant, not on batching.
This is how the paper's graphs were built. Rebuilding the 41 bundled example pairs from their
structures gives the same edges, masks and node features as the paper's graphs (largest
difference 3e-5, float32 rounding).

PDB parsing must match training. MadraX 0.0.5 keeps every alternate-location atom of a residue;
GUESSER sets `MADRAX_LEGACY_PARSING=1` so that newer MadraX versions parse the same way. For
structures with alternate locations, parsing one conformer instead changes some energy terms by
up to ~12 kcal/mol, which the model never saw in training.

Our fork, [davsjob/madrax](https://github.com/davsjob/madrax), is faster (pair search, angle
indices) and fixes batch- and order-dependent energies. In its legacy parsing mode it gives the
same per-variant energies as 0.0.5 on the 41 example pairs. Use it for large builds; use 0.0.5
for an exact rebuild.

## Training

`guesser train` reproduces one ensemble member with the settings of the training-parameter table (Supplementary Information): four GATv2 layers
of width 256 with four heads, dropout 0.2, AdamW (learning rate 10⁻⁴, weight decay 10⁻⁴,
cosine annealing over 100 epochs), batch size 128, gradient-norm clipping at 1.0, evidential
regularizer weight 0.05 annealed from 0 over the first 30 epochs, antisymmetry weight
λ_anti = 1.0, and early stopping on validation r with patience 25. Each training variant is used
forward and reversed by swapping the wild-type and mutant graphs, and the loss adds a reverse
pass. The data are the MegaScale single and double mutations with the ThermoMPNN-D splits; the
released members used seeds 42–49. (`coord_noise_sigma` only acts on graphs that carry Cα
coordinates; graphs from `build-graphs`, including the paper's, do not, so it had no effect.)

The defaults equal the command that trained the released members on the cluster
(`main_30_07.py --model Ultimate --num_layers 4 --hidden_dim 256 --epochs 100 --lr 1e-4
--batch_size 128 --edl_lambda_reg 0.05 --edl_fix_mode A --double_weight 1.0 --alpha_mode unbounded
--standardize_targets none --lambda_antisym 1.0`). On the same graphs and seed, `guesser train` and
that code give bit-identical checkpoints on a CPU with one thread. The shuffling depends on the
order of the training list, and `build-graphs` writes graphs grouped by structure, so pass the
order file shipped in the repo (`--order training/megascale_train_order.csv`) to train in the
released members' order. GPU training is in general not bit-exact
from run to run, so expect a retrained member to agree with the released one to within
seed-level variation rather than exactly.

```bash
# graphs from the deposited inputs (needs MadraX; a sharded version is in scripts/slurm/build_graphs.sbatch)
guesser build-graphs --table $GUESSER_DATA/inputs/megascale_train/Megascale-S-train.xlsx \
    $GUESSER_DATA/inputs/megascale_train/Megascale-D-train.xlsx --pdb-dir $GUESSER_DATA/inputs/megascale_pdb --out graphs/train.pt
# (same for megascale_val -> graphs/val.pt and each benchmark)

# one ensemble member in the released members' training order (scripts/slurm/train_ensemble.sbatch trains all eight)
guesser train --train graphs/train.pt --val graphs/val.pt --order training/megascale_train_order.csv \
    --seed 42 --out-dir runs/ --name guesser_S42

# per-member prediction files in the layout the analysis reads (all benchmarks: see the script)
python scripts/predict_benchmarks.py --out my_data/predictions --weights runs/guesser_S4*_best_weights.pt \
    mega_test=$GUESSER_DATA/graphs/megascale_test_r9.pt s669=$GUESSER_DATA/graphs/s669_r9.pt

# integrated-gradients explanations with your members
guesser explain --dataset graphs/s669.pt --weight_file weights/guesser_S42.pt --seed 42 --pdb_dirs s669_pdbs/ --out_prefix out/s669_S42
guesser merge-explanations --seed_files "out/s669_S*_raw_data.pt" --out_prefix out/s669 --save_h5
```

The ablations of Supplementary Table S5 and Extended Data Fig. 2 use the same command with one
change each (seeds 42–45); their predictions are in `ablations/` of the data folder and
`analysis/tables/ablation_table.py` recomputes every number of Table S5 and the figure from them:

| ablation | change |
| --- | --- |
| Singles only | `--mutation_type single` |
| MadraX features only | `--feature_set madrax_only` |
| No MadraX features | `--feature_set no_madrax` |
| No physics module | `--use_physics false` |
| No epistasis module | `--use_epistasis false` |
| EDL λ = 0.01, 0.1, 1.0 | `--edl_lambda_reg 0.01` (etc.) |
| Radius 7, 11, 13, 15 Å | graphs built with `guesser build-graphs --radius 7` (etc.) |

## Reproducing the figures and tables

Download the data folder from Zenodo (DOI: TODO). It holds the per-member predictions on every
benchmark, the integrated-gradients explanation files, the ablation predictions, the training
logs of the eight members, two reference files, the mutation tables and structure files of every
data set as used, and the graph pairs (layout in
[`scripts/export_release_data.py`](scripts/export_release_data.py)). Then:

```bash
GUESSER_DATA=/path/to/data bash analysis/run_all.sh
```

This writes the paper's figures and tables to `results/paper/` (`Figure_1` … `Figure_5`,
`Extended_Data_Figure_1` … `Extended_Data_Figure_6`, `Table_1`, `Supplementary_Table_S3/S5/S6`), with the intermediate tables
and key numbers of each analysis in `results/`.

| in the paper | script (in `analysis/`) |
| --- | --- |
| Fig. 1 Local physics-informed evidential GNN for single and double mutations | `figures/fig1_build.py` |
| Fig. 2 Predictive accuracy and close-contact epistasis on MegaScale | `figures/fig2_accuracy_epistasis.py` (numbers: `figures/epistasis_numbers.py`) |
| Fig. 3 Calibration and error rejection on MegaScale | `figures/fig3_calibration_rejection.py` (curves: `audits/binned_selective_prediction.py`) |
| Fig. 4 Practical utility of epistemic uncertainty across variants, proteins, and positions | `figures/fig4_variant_protein_position.py` (inputs: `figures/fig_selection_data.py`, `selection_bootstrap.py`, `attribution/deepdive_protein_flagging.py`, `figures/positional_csvs.py`, `fig_positional_render.py`) |
| Fig. 5 Burial-dependent stability rules and decoupled attribution of confidence | `figures/fig5_rules.py` (inputs: `attribution/deepdive_uncertainty_attribution.py`, `deepdive_attribution_mechanisms.py`) |
| Extended Data Fig. 1 Experimental additivity and learned non-additivity of double mutants | `figures/ed_fig1_additivity.py` |
| Extended Data Fig. 2 Component ablations across single- and double-mutant benchmarks | `figures/ed_fig2_ablations.py` |
| Extended Data Fig. 3 Evidential uncertainty versus inter-seed ensemble spread | `figures/ed_fig3_sigma_vs_ensemble_sd.py` (curves: `figures/sd_coverage_curves.py`) |
| Extended Data Fig. 4 Within-bin error rejection and variant-selection threshold sweeps | `figures/ed_fig4_selective_sweeps.py` |
| Extended Data Fig. 5 Protein- and position-level uncertainty diagnostics on MegaScale-S | `figures/ed_fig5_position_protein_diagnostics.py` (numbers: `figures/recompute_numbers.py`) |
| Extended Data Fig. 6 Packing dominance in double mutants and spatial locality of environment attributions | `figures/ed_fig6_doubles_packing_locality.py` (CI: `figures/ed6_volume_share.py`) |
| Table 1 Benchmark datasets and performance compared with published methods (GUESSER columns) | `tables/table1_benchmarks.py` |
| Extended Data Fig. 2 numbers | `tables/ablation_table.py` |
| Supplementary Table S1 (hyperparameters) | `guesser/training.py` defaults; exact cluster command in [REPRODUCIBILITY.md](REPRODUCIBILITY.md) |
| Supplementary Table S2 (node features) | `guesser/features.py` |
| Supplementary Table S3 (DMS assays) | `tables/table1_benchmarks.py` (`table_s3_dms.csv`) |
| Supplementary Table S4 (protein-flagging thresholds) | `attribution/protein_flagging_intra_thresholds.py` |
| Supplementary Table S5 (ablations) | `tables/ablation_table.py` (`table_s5_ablations.csv`) |
| Supplementary Table S6 (uncertainty measures) | `tables/table_s6_uq_measures.py` (`table_s6_uq_measures.csv`) |
| Supplementary Table S7 (burial shifts) | `audits/verify_attribution_section/part_e_table23.py` |
| Attribution results | `attribution/` and `audits/verify_attribution_section/` |

See [`analysis/README.md`](analysis/README.md) for the individual analyses. A released
explanation file can be read on its own with `guesser.explain.h5.ExplanationFile` (numpy and
h5py only); `ef.readme` describes every field.

## Repository layout

```
guesser/          the model package
  model.py        GUESSER
  structure.py    neighbourhoods, Cα graph, SASA, MadraX
  graphs.py       graph construction, mutation parsing
  features.py     the 23 node features
  datasets.py     graph pairs, forward/reverse augmentation
  training.py     evidential loss with antisymmetry, train()
  inference.py    ensemble prediction and uncertainties
  explain/        integrated gradients: per-member run, ensemble merge, HDF5 format
  cli.py          the guesser command
analysis/         figures and tables of the paper
weights/          guesser_S42.pt … guesser_S49.pt, the eight ensemble members
examples/         41 bundled graph pairs with reference outputs
notebooks/        quickstart.ipynb
scripts/          data-folder export, benchmark prediction files, shard merging, SLURM examples
docs/             the cluster environment of the paper's runs (cluster_pip_freeze.txt)
tests/            pytest suite
```

## Citation

See `CITATION.cff`.

## License and third-party data

The code is under the MIT license (`LICENSE`). MadraX is a separate dependency under the
Apache 2.0 license. The training and benchmark data (MegaScale, FireProt-HF, SSYM, S669, PTMUL-D and the
ProteinGym deep mutational scans) belong to their original authors; please cite them when
you use the deposited data.
