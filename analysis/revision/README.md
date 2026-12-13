# MarginRank-DG revision analyses

These scripts reproduce the additional analyses reported in Supplementary
Methods S1 and S3 and Tables S3 and S5. They use the archived development
inputs and the original frozen predictions. The overlap analysis repeats model selection
within development folds. The external checks use the original scores and
leave the frozen model and thresholds unchanged.

## Software and access

Use a checkout containing the [revision scripts](./) and the original
[development workflow](../36_v4_marginrank_nested.py).

- The [base revision](https://github.com/zhigang13qfvdsfx/MarginRank-DG/tree/2f78ce8f0b5e7b6e4f62d2417b5fba3ebadc5a9f) preserves the original scoring release.
- The frozen model SHA-256 is `4ae839a9326ffd4fe5e8f6413fc832688b4090bbfb52f9958404b76e28ab0b41`.

Use a separate Python 3.12 environment for the revision analyses.
The [requirements file](requirements-revision.txt) records versions used with
Python 3.12.14. They differ from some dependencies of the packaged scorer.
Use the original release environment for installing and running the scorer.
Set PYTHONPATH to the absolute path of the repository's src directory for
the analysis environment. Do not use Python's -O option. Input consistency
checks use assertions. The analysis scripts expect prepared research data.
The public scoring package alone does not contain these inputs.

In the examples, start in the directory containing the two analysis scripts.
Replace REPO, DATA, RESULTS and PURIST_DIR with the appropriate local paths.
RESULTS refers to the original analysis outputs, including locally retained
predictions. Use new output directories to preserve the original files.
Install the listed analysis dependencies with

    python -m pip install -r requirements-revision.txt

## Development overlap

Prepare the 11 original domains following the source notes, script 35 and
the clinical file map in script 36. DATA/processed should contain the
clinical CSV files and the files named DOMAIN_v4_single_sample_rank.parquet
with the domain name lower-cased and hyphens replaced by underscores.

    python development_overlap_sensitivity.py REPO/analysis/36_v4_marginrank_nested.py DATA/processed rerun_overlap

The script compares within-sample ranks and time/event concordance.
Rank neighbours provide evidence of overlap without proving every identity.
The two `match_*.json` files contain aggregate concordance and match counts.
The larger submissions are retained. GSE62452 and GSE85916 are omitted
from every training and evaluation split in this sensitivity analysis.
The original rank universe is held fixed. Each outer training set repeats
selection among the 56 candidates. An additional fixed fit is descriptive.
In overlap_sensitivity_outer.csv, uno_c and harrell_c describe the nested
procedure. The fixed_uno and fixed_harrell columns describe the latter fit.
The eight retained datasets have 1,037 records and 662 deaths. The equally
weighted nested mean is 0.613 (range 0.571 to 0.670).

## Frozen-score checks and published comparisons

Use the same data versions and sample identifiers as the original analysis.
The required files are listed below. Data access follows source conditions.

- DATA/processed includes the ten primary clinical CSVs named by DEV in
  revision_checks.py, paca_ca_v4_fresh_clinical.csv and
  paca_ca_v4_fresh_expression.parquet.
- DATA/raw/hgnc_complete_set_20260721.txt contains the HGNC mapping snapshot.
- DATA/raw/icgc_release28/headers/exp_seq.tsv.gz and
  `DATA/raw/icgc_release28/data/PACA-CA/<donor>/exp_seq/*.gz` supply the
  ICGC normalised read counts. Use the same release and analysis identifiers.
- DATA/raw/paad_iatlas_prince_2022 contains data_clinical_sample.txt,
  data_clinical_patient.txt and data_mrna_seq_expression.txt from cBioPortal.
- RESULTS contains 39_v4_final_feature_coefficients.csv,
  41_v4_paca_ca_predictions.csv and 48_v4_prince_predictions.csv.
  Retain the original row order for exact bootstrap replication.

Run the following command from the revision script directory.

    python revision_checks.py --data DATA --results RESULTS --output rerun_checks --bootstrap 2000 --purist PURIST_DIR

The PurIST comparison is optional and for authorised non-profit research
only. Obtain the files separately from the [PurIST repository](https://github.com/naimurashid/PurIST/tree/ca0c426bbd356357e6c6f9b225e5c98b3a263038) under the authors' terms.
The script reads fitteds_public_2019-02-12.Rdata, example.Rdata and README.md.
It checks all ten published example probabilities to within 1e-9 before
applying the eight active pair rules and logistic coefficients. No PurIST
model files are included. Omit --purist PURIST_DIR to skip this comparison.
Reference https://doi.org/10.1158/1078-0432.CCR-19-1467

The Chen comparison uses the gene-level microarray PC1 loadings in S6 Table
from Chen et al. (2015), https://doi.org/10.1371/journal.pone.0133562.s011
The RNA-seq adaptation uses log2(1 + count) and population z scores in 166
complete profiles. It does not recreate the original assay or its cutoffs.
Two profiles were missing both HIST1H3H and TMPRSS3. The paired comparison
uses the same 166 donors for both scores. The PurIST comparison uses 168.

## Interpreting the aggregate results

- concordance_checks.csv gives 36-month PACA-CA and 18-month PRINCE Uno C.
  The reference is MarginRank-DG using pooled development weights within
  that row's subset. ref_minus_est subtracts the row estimate from this
  reference before rounding. delta_lo and delta_hi are paired percentile
  limits. Cohort weights use that cohort's Kaplan–Meier censoring curve
  re-estimated in each bootstrap sample. Scores are held fixed. Seeds are
  410040, 261215 and 480048 for PACA-CA, the Chen subset and PRINCE.
  Valid draws were 2,000, 2,000 and 1,999, respectively.
- cox_checks.csv reports the full and complete-case PACA-CA fits and the
  PRINCE variance comparison. The score scale is the full cohort SD.
  The two adjusted PRINCE rows refer to the same coefficients and penalty.
- prince_linkage.csv checks the sample, patient, expression and outcome
  linkage in the public extract. It cannot establish a trial data cut.
- model_directions.csv compares the marginal screening statistic with the
  coefficient of each of the 40 genes in the fitted model. Opposite signs
  are recorded in the discordant column.

The sensitivity analyses and published comparisons are post hoc.
The intervals are conditional on the frozen scores and available inputs.
Do not infer clinical utility or superiority from the point estimates.

## Repository layout and figure generation

The corresponding summary files are in [results/revision](../../results/revision/).
The two revised plotting scripts in the parent directory are numbered 50 and
52. The code expects the original local result tables, including individual
predictions, and results/revision/cox_checks.csv for Figure 7d. Access to
the aggregate tables alone is insufficient to regenerate every figure.
The plotting environment used matplotlib 3.11.2, seaborn 0.13.2, Pillow
13.0.0 and Poppler's pdftoppm. Run the plotting scripts from the repository
root once the result files are in place.

    python analysis/50_build_main_figures.py
    python analysis/52_build_supplementary_figures.py
