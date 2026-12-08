# Reproducibility

What the paper used, how each step is rerun from this repository and the data deposit, and the
checks we ran before release (December 2026, marked ✓).

## What the paper used

| step | paper | how to rerun |
| --- | --- | --- |
| Data and splits | MegaScale singles and doubles with the ThermoMPNN-D splits, unchanged; benchmarks checked for homology with MMseqs2 | tables in `inputs/` of the data deposit |
| Structures | the structure files in `inputs/` of the data deposit | same files |
| MadraX | 0.0.5, bitbucket.org/grogdrinker/madrax commit `bd247bd`, one call per variant | `pip install -e ".[structures]"` |
| Graphs | 9 Å neighbourhoods, Cα–Cα ≤ 9 Å edges, 23 node features | `guesser build-graphs` |
| Training | 8 members, seeds 42–49, one NVIDIA GH200 GPU each; environment in `docs/cluster_pip_freeze.txt` | `guesser train --order training/megascale_train_order.csv` |
| Ablations | seeds 42–45, one option changed each (README) | predictions in `ablations/` of the deposit |
| Explanations | integrated gradients, 64-point Gauss–Legendre, float64, 8 members | `guesser explain`, `guesser merge-explanations` |
| Figures and tables | | `analysis/run_all.sh` |

## Training settings

The defaults of `guesser train` are the settings of the released members (Supplementary Table S1):
four GATv2 layers of width 256 with four heads, dropout 0.2, AdamW (learning rate 10⁻⁴, weight
decay 10⁻⁴, cosine annealing to 10⁻⁶ over 100 epochs), batch size 128, gradient-norm clipping at
1.0, evidential regularizer weight 0.05 warmed up from 0 over 30 epochs, antisymmetry weight 1.0,
and early stopping on validation Pearson r with patience 25. Every training variant is also used
reversed (wild-type and mutant graphs swapped), and the loss adds a reverse pass.

They equal the command that trained the released members on the cluster:

```
main_30_07.py --model Ultimate --num_layers 4 --hidden_dim 256 --epochs 100 --lr 1e-4 --batch_size 128
    --edl_lambda_reg 0.05 --edl_fix_mode A --double_weight 1.0 --alpha_mode unbounded
    --standardize_targets none --lambda_antisym 1.0
```

## Building graphs

MadraX is called once per structure for the wild type and once per variant for the mutant (side
chains placed by `madrax.mutate` from a fixed template, no repacking), so each feature depends
only on the structure and the variant, not on how variants are batched. This is how the paper's
graphs were built.

MadraX 0.0.5 keeps every alternate-location atom of a residue when it parses a PDB file. GUESSER
sets `MADRAX_LEGACY_PARSING=1` so that MadraX versions that understand this switch parse the same
way. Parsing one conformer per residue instead changes some energy terms of structures with
alternate locations by up to ~12 kcal/mol, which the model never saw in training. For an exact
rebuild, use 0.0.5.

## Checks

- ✓ **Released weights.** `weights/guesser_S42.pt` … `S49.pt` are tensor-for-tensor identical to
  the best checkpoints of the eight training runs.
- ✓ **Inference.** `pytest` (`tests/test_reproduce_release.py`): the released members reproduce the
  paper's per-member outputs (μ, ν, α, β and the γ parts) on the 41 bundled graph pairs to 1e-4.
- ✓ **Graph building.** The 41 bundled pairs rebuilt from their structures (MadraX parsing every
  alternate location, as 0.0.5 does) match the paper's graphs: identical edges and masks, identical residue features and SASA, MadraX
  features to 3e-5.
- ✓ **Training.** On the same graphs and seed, `guesser train` and the original training script
  give bit-identical checkpoints and validation curves on a CPU with one thread. With more
  threads, or on a GPU, runs differ slightly from run to run (for the original code too).
- ✓ **Training order.** `--order` puts rebuilt graphs back in the exact order of the original
  training cache (`guesser/order.py`, `tests/test_order.py`).
- ✓ **Figures.** From a fresh clone and the data deposit, `analysis/run_all.sh` regenerates
  Figs. 1–4 and Extended Data Figs. 1–6 pixel-identical to the paper's; Fig. 5 differs only by one
  pixel of crop width.
- ✓ **Tables.** Table 1, Supplementary Tables S3 and S5 match the paper in every cell.
  Supplementary Table S6 matches in every cell but one rounding difference: S669 ρ(σ_e, |error|)
  is 0.18497 (0.18 to two decimals), shown as 0.19 in the paper.

## Things to know

- **Training order.** Mini-batch shuffling follows the order of the training list. `build-graphs`
  writes graphs grouped by structure, while the released members were trained in the order of the
  original cache; `--order training/megascale_train_order.csv` restores it. Without it the run is
  equally valid but draws different batches.
- **GPU nondeterminism.** A retrained member agrees with the released one to within seed-to-seed
  variation, not bit for bit.
- **Coordinate noise.** `guesser train` has a Cα-coordinate noise option (`coord_noise_sigma`,
  0.2 Å). It only acts on graphs that carry Cα coordinates, which the paper's graphs do not, so it
  had no effect on the released members.
