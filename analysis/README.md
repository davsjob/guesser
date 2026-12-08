# Paper analysis

One script per paper item. Each reads the data folder (`GUESSER_DATA`) and writes to `results/`
(`GUESSER_RESULTS`); the paper items land in `results/paper/` under their paper names.

```bash
GUESSER_DATA=/path/to/data bash analysis/run_all.sh     # about 1 h; runs the scripts below in order
```

| script | writes |
| --- | --- |
| `common.py` | (shared) paths, the ensemble loader, metrics, figure style and the text-overlap check |
| `attributions.py` | reads the explanation files once into `results/cache/`, then the attribution tables and numbers in `results/attribution/` |
| `fig1.py` … `fig5.py` | `Figure_1` … `Figure_5` (PDF + 600 dpi PNG); Fig. 1 also its components and an editable PPTX |
| `tables.py` | `Table_1`, `Supplementary_Table_S3` … `S7` |
| `extended_data.py` | `Extended_Data_Figure_1` … `6` |
| `key_numbers.py` | `key_numbers.json`: every number quoted in the text that no figure or table prints, one label each |

Definitions used throughout:

- **Ensemble.** μ is the mean of the eight members' γ; σ_e = sqrt(mean over members of β / (ν(α − 1))).
  The validation scale factor is s* = 1.708. Forward mutations only.
- **Burial.** Relative SASA: core < 0.20, boundary 0.20–0.50, surface ≥ 0.50.
- **Confidence intervals.** 95% protein-cluster bootstraps. Each bootstrap has a fixed seed, so reruns are identical.

`assets/` holds the Fig. 1 layout and template-graph geometry, the wild-type ΔG of the 20 MegaScale-D test proteins
(mean `dG_ML` of the wild-type rows of the MegaScale test table, for the assay-range check of Extended Data Fig. 1), and the structure renders used when PyMOL is not
installed. Supplementary Tables S1 and S2 are the defaults of `guesser train` and the feature definitions in
`guesser/features.py`.
