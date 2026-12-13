# MarginRank-DG

The released Python package, `transsurv-pdac` version 0.5.0, provides the frozen
MarginRank-DG relative-risk score for research in primary or resectable
pancreatic ductal adenocarcinoma.

## Install from GitHub

Use Python 3.12 in a fresh virtual environment. Package metadata pins the
runtime dependencies recorded for the frozen estimator.

```sh
python -m pip install "https://github.com/zhigang13qfvdsfx/MarginRank-DG/archive/refs/heads/main.zip"
transsurv-pdac --version
transsurv-pdac model-info
```

## Score expression data

```sh
transsurv-pdac score expression.tsv risk.tsv
```

Use one sample per row, a sample identifier in the first column and human gene
symbols in the remaining column headers. The scorer computes a continuous
relative-risk score and coverage fields. Optional within-batch percentiles and
tiers require at least 40 samples with non-zero score dispersion. The model
package is for research use.

The installed model file `transsurv_pdac_v4_marginrank_locked.joblib` has SHA-256
`4ae839a9326ffd4fe5e8f6413fc832688b4090bbfb52f9958404b76e28ab0b41`.

See [the analysis guide](analysis/README.md) for installation with analysis
dependencies and the expected layout for rebuilding the reported analyses.

## Revision analyses

The revision adds post hoc checks of the original analyses. The frozen model,
scoring software and decision thresholds are unchanged.

| Analysis | Code | Aggregate results |
| --- | --- | --- |
| Development overlap across eight retained datasets (Supplementary Table S3) | [Nested sensitivity analysis](analysis/revision/development_overlap_sensitivity.py) | [Outer-fold estimates](results/revision/overlap_sensitivity_outer.csv) and match counts for [GSE62452](results/revision/match_GSE62452.json) and [GSE85916](results/revision/match_GSE85916.json) |
| Cohort-specific censoring weights and paired comparisons with PurIST and the adapted Chen 15-gene score (Supplementary Table S5) | [Frozen-score checks](analysis/revision/revision_checks.py) | [Concordance and paired intervals](results/revision/concordance_checks.csv) |
| PACA-CA complete cases and PRINCE linkage and variance estimates | [Clinical checks](analysis/revision/revision_checks.py) | [Cox estimates](results/revision/cox_checks.csv) and [linkage counts](results/revision/prince_linkage.csv) |
| Marginal screening directions and fitted coefficients | [Direction checks](analysis/revision/revision_checks.py) | [Gene-level results](results/revision/model_directions.csv) |

The [reproduction guide](analysis/revision/README.md) lists the required inputs,
software versions and commands. The [main](analysis/50_build_main_figures.py)
and [supplementary](analysis/52_build_supplementary_figures.py) figure scripts
use the original local analysis outputs. Individual-level data and third-party
model files are excluded. Obtain PurIST separately under its authors' terms
for non-profit research.
