#!/usr/bin/env bash
# Regenerate every analysis table, key-number JSON and paper figure (Figs. 1-5, Extended Data Figs. 1-6, Table 1)
# from the data folder.
#   GUESSER_DATA=/path/to/data bash analysis/run_all.sh        (about 1 h on a laptop; the MegaScale H5 is 6.7 GB)
# Outputs go to $GUESSER_RESULTS (default: results/); the paper items are copied to results/paper/. Needs numpy, pandas,
# scipy, h5py, matplotlib, seaborn, scikit-learn and pillow; the structure renders also use PyMOL (without it, the renders
# in analysis/figures/assets/ are used) and the editable Fig. 1 PPTX uses python-pptx (skipped without it). The figures
# are laid out for Arial; another sans-serif font is used if Arial is not installed.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${PYTHON:-python}
RES=$($PY -c "import sys; sys.path.insert(0, '$HERE'); import paths; print(paths.RESULTS)")
step() { echo; echo "=== $*"; }

step "1. attribution: extract per-variant arrays from the explanation files, then tables and figures"
cd "$HERE/attribution"
if [ "${SKIP_EXTRACT:-0}" != 1 ]; then   # SKIP_EXTRACT=1 reuses results/cache from an earlier run
for d in megascale_test s669 ssym ptmul fphf; do $PY extract.py --dataset "$d" --stage all; done
# per-seed attributions: seed stability (all sets) and the uncertainty deep dive (MegaScale)
for d in megascale_test s669 ssym ptmul fphf; do
    for k in mut_mu ctx_mu; do $PY extract.py --dataset "$d" --stage seeds --key "$k"; done
done
$PY extract.py --dataset megascale_test --stage seeds --key mut_epistemic
fi
$PY analyses.py --all
$PY figures.py --all

step "2. attribution deep dives"
for s in deepdive_feature_direction deepdive_attribution_mechanisms deepdive_composition_bias \
         deepdive_uncertainty_attribution deepdive_structure_checks deepdive_epistasis_route \
         deepdive_reverse_antisymmetry deepdive_uq_structure deepdive_protein_flagging \
         protein_flagging_intra_pooled protein_flagging_intra_thresholds \
         epi_pair_distances deepdive_epistasis_distance deepdive_doubles_error_distance; do
    echo "--- $s"; $PY "$s.py"
done

step "3. audits: attribution-section checks, selective prediction, uncertainty measures per benchmark"
cd "$HERE/audits/verify_attribution_section"
for s in part_a_mu part_a2_dssp part_b_sigma part_c_doubles_limits part_d_predbins part_e_table23 part_f_doubles_predbins; do
    echo "--- $s"; $PY "$s.py"
done
cd "$HERE/audits"
cd "$RES/audits"
for m in singles doubles plot; do $PY "$HERE/audits/normalized_selective_prediction.py" "$m"; done
for s in binned_selective_prediction uq_measures_benchmarks; do
    echo "--- $s"; $PY "$HERE/audits/$s.py"
done

step "4. figures (working directory: $RES/figures)"
cd "$RES/figures"
F="$HERE/figures"
A="$RES/attribution"; AU="$RES/audits"
PRED=$($PY -c "import sys; sys.path.insert(0, '$HERE'); import paths; print(paths.PRED_DIR)")
mkdir -p data parts extended_data
echo "--- inputs"
$PY "$F/build_uq_cache.py"                              # data/mega_test_uq.csv, mega_val_uq.csv
$PY "$F/uq_metrics.py"                                  # AUCO / ENCE key numbers
$PY "$F/uq_numbers_intra.py"
$PY "$F/fig_selection_data.py"                          # data/figure_selection_numbers.csv
$PY "$F/selection_bootstrap.py"                         # data/fig4_selection_bootstrap.csv
$PY "$F/epistasis_numbers.py"                           # data/epistasis_fig_key_numbers.json, _per_protein_ranking.csv
$PY "$F/positional_csvs.py" ""                          # data/positional_intra_megascale_v2.csv, positional_2k5h_intra.csv
$PY "$F/sd_coverage_curves.py" "$PRED" "$AU/binned_selective_prediction/coverage_curves.csv" data/coverage_curves_with_sd.csv
$PY "$F/fig1_extract_ig.py"                             # data/2k5h_pos40_ig.npz
$PY "$F/recompute_numbers.py"                           # data/recomputed_numbers.json, positional_g0_vs_mae.csv
$PY "$F/ed6_volume_share.py"                            # data/ed6_volume_share.json
$PY "$HERE/tables/ablation_table.py"                    # Table S5 and results/tables/ablation_table.csv (Extended Data Fig. 2)
$PY "$HERE/tables/table_s6_uq_measures.py"              # Table S6
if $PY -c "import pymol" 2>/dev/null; then
    $PY "$F/fig1_render_structure.py"                   # parts/2k5h_L74_r2.png
    $PY "$F/fig_positional_render.py"                   # parts/fig_positional_render_{sigma,mae}.png
else
    echo "PyMOL not installed: using the renders in analysis/figures/assets/"
    cp "$F/assets/2k5h_L74_r2.png" "$F/assets/fig_positional_render_sigma.png" "$F/assets/fig_positional_render_mae.png" parts/
fi
echo "--- main figures"
$PY "$F/fig1_build.py"                                                                  # Fig. 1
$PY "$F/fig2_accuracy_epistasis.py" "$PRED" .                                           # Fig. 2
$PY "$F/fig3_calibration_rejection.py" "$PRED" "$AU/binned_selective_prediction/coverage_curves.csv" .   # Fig. 3
$PY "$F/fig4_variant_protein_position.py" data/figure_selection_numbers.csv "$A/deepdive_protein_flagging/per_protein_N15.csv" \
    parts data/fig4_selection_bootstrap.csv .                                           # Fig. 4
$PY "$F/fig5_rules.py" .                                                                # Fig. 5
echo "--- Extended Data figures"
$PY "$F/ed_fig1_additivity.py" extended_data
$PY "$F/ed_fig2_ablations.py" extended_data
$PY "$F/ed_fig3_sigma_vs_ensemble_sd.py" "$PRED" data/coverage_curves_with_sd.csv extended_data
$PY "$F/ed_fig4_selective_sweeps.py" "$AU/binned_selective_prediction/per_bin.csv" data/figure_selection_numbers.csv extended_data
$PY "$F/ed_fig5_position_protein_diagnostics.py" extended_data
$PY "$F/ed_fig6_doubles_packing_locality.py" extended_data

step "5. Table 1 and the paper items under their paper names"
$PY "$HERE/tables/table1_benchmarks.py"                 # Table 1 (GUESSER columns) and the per-assay DMS table
P="$RES/paper"; mkdir -p "$P"
cp "$RES/tables/table1_benchmarks.csv" "$P/Table_1.csv"
for t in s3_dms s5_ablations s6_uq_measures; do        # Supplementary Tables S3, S5, S6
    s=$(echo "${t%%_*}" | tr s S)
    if [ -f "$RES/tables/table_$t.csv" ]; then cp "$RES/tables/table_$t.csv" "$P/Supplementary_Table_$s.csv"; fi
done
n=1
for f in fig1_overview fig2_accuracy_epistasis fig3_calibration_rejection fig4_variant_protein_position fig5_rules; do
    for e in pdf png; do cp "$RES/figures/$f.$e" "$P/Figure_$n.$e"; done; n=$((n + 1))
done
n=1
for f in ed_fig1_additivity ed_fig2_ablations ed_fig3_sigma_vs_ensemble_sd ed_fig4_selective_sweeps \
         ed_fig5_position_protein_diagnostics ed_fig6_doubles_packing_locality; do
    for e in pdf png; do cp "$RES/figures/extended_data/$f.$e" "$P/Extended_Data_Figure_$n.$e"; done; n=$((n + 1))
done
[ -f "$RES/figures/fig1_overview.pptx" ] && cp "$RES/figures/fig1_overview.pptx" "$P/Figure_1.pptx"
echo; echo "done: results in $RES (paper figures and tables in $RES/paper; text-overlap check in $RES/figures/data/overlap_report.json)"
