# Reproducibility

What was used for the paper, and how each step can be rerun from this repository and the data
deposit. Checks marked ✓ were run before release (December 2026).

## What the paper used

| step | paper | here |
| --- | --- | --- |
| Data splits | MegaScale singles and doubles with the ThermoMPNN-D splits, unchanged; benchmarks checked for homology with MMseqs2 | tables in `inputs/` of the data folder |
| Structures | the files in `inputs/` of the data folder (benchmark PDBs as cleaned for the paper) | same files |
| MadraX | 0.0.5, bitbucket.org/grogdrinker/madrax commit `bd247bd`, one call per variant | `pip install -e ".[structures]"` |
| Graphs | 9 Å neighbourhoods, Cα–Cα ≤ 9 Å edges, 23 node features | `guesser build-graphs`; the paper's graphs are in `graphs/` of the data folder |
| Training | 8 members, seeds 42–49, one NVIDIA GH200 GPU each; environment in `docs/cluster_pip_freeze.txt` | `guesser train` (defaults = paper settings) |
| Ablations | seeds 42–45, one change each | README, "Training"; predictions in `ablations/` |
| Explanations | integrated gradients, 64-point Gauss–Legendre, float64, 8 members | `guesser explain`, `guesser merge-explanations` |
| Figures, tables | | `analysis/run_all.sh` |

## Checks

- ✓ **Released weights.** `weights/guesser_S42.pt` … `S49.pt` are tensor-for-tensor identical to the
  best checkpoints of the eight training runs.
- ✓ **Inference.** `pytest` (tests/test_reproduce_release.py): the released members reproduce the
  paper's per-member outputs (μ, ν, α, β, γ components) on 41 bundled graph pairs to 1e-4.
- ✓ **Training code.** On the same graphs and seed, `guesser train` and the original training script
  with the paper's command give bit-identical checkpoints and validation curves (CPU, one thread).
  With more threads, or on a GPU, runs differ slightly from run to run (also for the original code).
- ✓ **Graph building.** The 41 example pairs rebuilt from their structures match the paper's graphs:
  identical edges and masks, residue features and SASA identical, MadraX features to 3e-5.
- ✓ **Supplementary Table S5 and Extended Data Fig. 2.** All 13 configurations × 7 benchmarks and
  the SSYM fwd + rev column are recomputed from the deposited ablation predictions
  (`analysis/tables/ablation_table.py`) and match the paper in every cell.
- ✓ **Supplementary Table S6.** AUCO, ρ, ENCE and r_50% on all six benchmarks are recomputed from the
  released predictions (`analysis/tables/table_s6_uq_measures.py`) and match the paper in every cell
  except one rounding difference (S669 ρ(σ_e, |error|) is 0.18497 (0.18 to two decimals); the paper shows
  0.19), including which bootstrap CIs exclude zero.

## Things to know

- **Retraining order.** Mini-batch shuffling follows the order of the training list. A rebuilt list
  is grouped by structure, while the released members were trained in the order of the original
  cluster cache. `guesser train --order training/megascale_train_order.csv` restores that
  order (`guesser/order.py`; repeated measurements of one mutation are matched by their ΔΔG).
  Without it the run is equally valid but draws different batches.
- **GPU nondeterminism.** A retrained member agrees with the released one to within seed-level
  variation, not bit for bit.
- **Coordinate noise.** The training code has a Cα-coordinate noise option (`coord_noise_sigma`,
  0.2 Å). It only acts on graphs that carry Cα coordinates, which the paper's graphs do not, so it
  had no effect on the released model.
- **MadraX parsing.** MadraX 0.0.5 keeps every alternate-location atom. GUESSER sets
  `MADRAX_LEGACY_PARSING=1` so that newer MadraX versions parse structures the same way; parsing
  one conformer instead changes the energies of structures with alternate locations, which the
  model was not trained on.
