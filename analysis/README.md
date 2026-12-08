# Paper analysis

This folder holds every script behind the manuscript's figures and quoted numbers. Each script
reads the data folder (`GUESSER_DATA`) and writes to `results/` (`GUESSER_RESULTS`). Both
locations are set in [`paths.py`](paths.py). [`run_all.sh`](run_all.sh) runs everything in
dependency order.

```bash
GUESSER_DATA=/path/to/data bash analysis/run_all.sh
```

Throughout the paper, sigma_e = sigma_intra = sqrt(mean over the 8 members of beta / (v (alpha − 1))),
in the column `intra_epistemic_std` (or `sigma_intra`). The validation scale factor is s* = 1.708.
Only forward mutations are used unless a script says otherwise.

## attribution/

This is the analysis of the Integrated-Gradients explanations. It produces the attribution
numbers quoted in the paper and the inputs of Fig. 2C-D, Fig. 4C-D, Fig. 5 and Extended Data Figs. 1, 5 and 6.

| script | role |
| --- | --- |
| `config.py` | feature names, tier/burial/shell definitions, palette (paths from `paths.py`) |
| `extract.py` | one pass over each explanation H5 → `results/cache/<ds>/` (per-variant table, geometry, attribution sums) |
| `analyses.py` | A0 sanity, A1 driving forces, A2 environment, A3 localisation, A4 epistasis, A5 uncertainty → `results/attribution/<ds>/` |
| `figures.py` | per-dataset attribution figures and the cross-dataset comparison |
| `deepdive_*.py` | the deep dives quoted in the text: feature direction, substitution-class mechanisms, composition bias, uncertainty attribution, structure checks (DSSP, pLDDT), epistasis route, reverse/antisymmetry, structure quality, protein flagging, epistasis vs distance |
| `epi_pair_distances.py` | side-chain-aware distances of MegaScale double-mutant site pairs |

The definitions used in these scripts:

- Mutation IG (`signed_attr_<t>`) integrates x_diff from 0 to x_mt − x_wt, with the WT
  features fixed, and sums to μ − μ_null.
- Environment IG (`signed_attr_<t>_wt`) integrates x_wt from the per-graph node mean to x_wt,
  with x_diff fixed.
- Burial is relative SASA with the Tien et al. 2013 maximum ASA: core < 0.20, boundary
  0.20–0.50, surface ≥ 0.50.
- CIs are 95% protein-cluster bootstraps.
- Non-additivity is E = ΔΔG_AB − (ΔΔG_A + ΔΔG_B), with the singles taken from the MegaScale
  lookup for E_exp and from the model's own single-mutant predictions for E_calc.

## audits/

| script | role |
| --- | --- |
| `verify_attribution_section/part_*.py` | independent recomputation of every number in the attribution section |
| `binned_selective_prediction.py` | error rejection globally and within bins of predicted ΔΔG (curves of Fig. 3B-C, Extended Data Fig. 4A-B) |
| `normalized_selective_prediction.py` | the same with σ_e normalised by its typical value at the same predicted ΔΔG (bin-edge check) |
| `uq_measures_benchmarks.py` | AUCO and ρ with the absolute error for σ_a, σ_e and 1/Φ on every benchmark |

## tables/

| script | role |
| --- | --- |
| `table1_benchmarks.py` | GUESSER columns of Table 1 (n, r, ρ, RMSE per benchmark) and ρ per DMS assay |
| `ablation_table.py` | Supplementary Table S5: Pearson r per seed on all seven benchmarks for the full model and the 12 ablations (seeds 42-45), and the SSYM fwd + rev bias, from `ablations/` in the data folder; also read by Extended Data Fig. 2 |
| `table_s6_uq_measures.py` | Supplementary Table S6: AUCO and Spearman ρ of σ_a, σ_e and 1/Φ, ENCE of s*σ_e, within-bin r at 50% kept, with protein-bootstrap CIs |

`run_all.sh` copies Table 1 and the figures to `results/paper/` under the paper's numbering.

## figures/

These scripts make Figs. 1-5 and Extended Data Figs. 1-6. They run with `results/figures/` as
the working directory, which `run_all.sh` sets; [`figpaths.py`](figures/figpaths.py) says where
each one reads and writes. Every figure is a vector PDF plus a 600 dpi PNG at its final size
(180 mm wide; Extended Data Fig. 2 is 120 mm), and is passed through a text-overlap and clipping
check ([`ncs_check.py`](figures/ncs_check.py), report in `results/figures/data/overlap_report.json`).

Inputs computed first (`results/figures/data/`):

| script | writes | used by |
| --- | --- | --- |
| `build_uq_cache.py` | per-variant ensemble μ, σ_e, σ_a, 1/Φ (`mega_test_uq.csv`, `mega_val_uq.csv`) | Fig. 1, positional tables |
| `fig_selection_data.py` | wrong-selection rates with 95% protein-bootstrap CIs (`figure_selection_numbers.csv`) | Fig. 4A-B, ED Fig. 4C-F |
| `selection_bootstrap.py` | protein-bootstrap CIs of the Fig. 4A-B bars (`fig4_selection_bootstrap.csv`) | Fig. 4A-B |
| `epistasis_numbers.py` | learned vs measured epistasis by distance, per-protein ranking | Fig. 2C-D, ED Fig. 1B |
| `positional_csvs.py` | per-position σ_e and MAE, 28 MegaScale-S proteins and 2K5H | Fig. 4E, ED Fig. 5C |
| `sd_coverage_curves.py` | error-rejection curves with the ensemble spread SD(γ_s) added | ED Fig. 3 |
| `fig1_extract_ig.py` | IG of μ and log σ_e for the 2K5H L40X variants (`2k5h_pos40_ig.npz`) | Fig. 1 |
| `recompute_numbers.py` | L40D numbers, MegaScale-S protein flagging, per-position ρ of MAE with σ_e, g0 and g − g0 | Fig. 1, ED Fig. 5 |
| `ed6_volume_share.py` | per-feature variance shares of the μ attributions with protein-bootstrap CIs | ED Fig. 6A |
| `fig1_render_structure.py`, `fig_positional_render.py` | PyMOL renders of 2K5H (`results/figures/parts/`) | Fig. 1A, Fig. 4E |
| `uq_metrics.py`, `uq_numbers_intra.py` | AUCO, ENCE and σ_e numbers quoted in the text | text |

The figures:

| item | script | content |
| --- | --- | --- |
| Fig. 1 | `fig1_build.py` (+ `fig1_lib.py`, `fig1_layout.json`) | overview: 2K5H and its local graph, graphs of single and double mutants, the model, μ and σ_e around L40, the L40D attributions; also writes an editable PPTX |
| Fig. 2 | `fig2_accuracy_epistasis.py` | MegaScale-S/-D parity; learned epistasis by Cα–Cα distance; per-protein ranking of doubles |
| Fig. 3 | `fig3_calibration_rejection.py` | calibration (ENCE), MAE and Pearson r of the kept predictions as σ_e removes the rest |
| Fig. 4 | `fig4_variant_protein_position.py` | variant selection, protein flagging (FireProt-HF, MegaScale-D), per-position σ_e vs MAE |
| Fig. 5 | `fig5_rules.py` | burial-dependent rules for μ and log σ_e from the mutation attributions |
| ED Fig. 1 | `ed_fig1_additivity.py` | experimental additivity of doubles; learned vs measured non-additivity |
| ED Fig. 2 | `ed_fig2_ablations.py` | component ablations (values of the ablation runs, typed in) |
| ED Fig. 3 | `ed_fig3_sigma_vs_ensemble_sd.py` | σ_e against the plain ensemble spread SD(γ_s): calibration and error rejection |
| ED Fig. 4 | `ed_fig4_selective_sweeps.py` | error rejection within bins of predicted ΔΔG; selection threshold sweeps |
| ED Fig. 5 | `ed_fig5_position_protein_diagnostics.py` | MegaScale-S protein flagging, per-position ρ with σ_e, g0 and g − g0, 2K5H trace |
| ED Fig. 6 | `ed_fig6_doubles_packing_locality.py` | packing share of the μ attributions in doubles; locality of the environment attribution |

Shared style: `cstyle.py` (Figs. 2-3), `ed_style.py` (Extended Data), `paper_style.py` (Fig. 5).
The structure renders need `pymol-open-source`; without it, `run_all.sh` uses the renders in
`figures/assets/`, which also holds the node and edge geometry of the Fig. 1 template graphs.
