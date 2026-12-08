#!/usr/bin/env bash
# Regenerate every paper figure, table and quoted number from the data folder:
#   GUESSER_DATA=/path/to/data bash analysis/run_all.sh        (about 1 h on a laptop; the MegaScale H5 is 6.7 GB)
# Outputs go to $GUESSER_RESULTS (default: results/); the paper items are in results/paper/. SKIP_EXTRACT=1 reuses the
# attribution cache of an earlier run. PyMOL (structure renders; else the copies in analysis/assets/ are used) and
# python-pptx (editable Fig. 1) are optional. The figures are laid out for Arial; another sans-serif font is used if it is missing.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY=${PYTHON:-python}
for s in attributions fig1 fig2 fig3 fig4 fig5 tables extended_data key_numbers; do
    echo "=== $s"; $PY "$s.py"
done
echo "done: paper figures, tables and key_numbers.json in ${GUESSER_RESULTS:-results}/paper (text check: intermediate/overlap_report.json)"
