# synthtan_integration: methods history of the Table 4 integration benchmark

This folder records how the logistic regression results in Table 4 of the ELIXIR BioHackathon Europe 2026
manuscript were produced. It is a **record of the methods used, not maintained software**. All data are synthetic
(SynthTAN v0.1). No patient data are involved, and the input data are not included here.

Table 4 is a post-hackathon analysis. We compared genome-only, protein-only and combined patient representations
for recovering six simulated genomic events in 200 synthetic tumor/normal patients, with a 100-patient cohort as a
second test. It is not an Evo 2 experiment, not early fusion and not a clinical endpoint.

## Contents

| File | What it is |
|---|---|
| `integration_table.py` | The scorer, as run on December 14, 2026 (see "Provenance"). |
| `results/per_fold_auroc.csv` | Test AUROC and chosen penalty C for every cohort × target × representation × outer fold (715 rows). |
| `results/summary_auroc.csv` | Mean, sample SD and count over the five folds (143 rows). The n=200 rows give Table 4. |
| `results/run_info.json` | Settings, seed, package versions, input hash prefixes, PCA variance and module sizes. |
| `table4.csv` | The 60 logistic regression cells and the 12 SVM cells of Table 4, each with its source. |
| `inputs/` | The scripts that made the scorer's inputs, copied unmodified from commit `fd77ecb` (see below). |
| `input_sha256.txt` | SHA-256 of the 190 input files the scorer reads, relative to the ProGenome project root. |
| `environment.txt` | Package versions used. |

## Pipeline, in order

1. **Synthetic cohorts.** SynthTAN v0.1 cohorts of 200 and 100 patients, converted to ProLM inputs by
   `../synthtan_prolm/make_prolm_inputs.py`. That file is already in this repository, identical to the version used.
2. **Outer folds and ProLM embeddings.** Five folds stratified on MOT1_A. In each fold, ProLM was trained from
   scratch on the training patients (80% fit, 20% validation for early stopping), jointly on all six tasks, and
   32-dimensional patient embeddings were exported for all patients (`inputs/cv_embeddings.py`). Its SHA-256
   `8eff845f…` matches the fingerprint stored with the embeddings.
3. **Shared fusion inputs** (`inputs/make_fusion_inputs.py`, `inputs/synthtan_to_haplograph.py`). These write the
   folds, labels, train/test lists, binary genome node states and ProLM tables, plus the 20 proteins with the
   largest absolute Welch t per target and fold.
4. **Genome embeddings per fold** (`inputs/run_genome_folds.sh`, `inputs/filter_graph_support.py`,
   `inputs/genome_patient_embeddings.py`). A graph built from each fold's training patients, with an edge filter
   requiring ≥3 carriers and non-carriers among training patients. Then 64-dimensional node2vec, and each patient's
   mean of standardized node vectors. No Evo 2. `inputs/fusion_README.md` describes the layout.
   - The shell script calls the repository-root scripts `1_build_graph.py` and `3_node_embeddings.py` as they
     were at commit `fd77ecb`. Those files have since been moved or renamed on `main` (`part1_haplograph/`).
5. **Scoring** (`integration_table.py`, ungrouped arms). See below.

## Scoring method

- **Targets:** MOT1_A, MOT1_B, MOT2_A, DOM, SUB2 and NULL_INDEP_A. SUB2 was not scored at n=100 because one test
  fold has no positives. NULL_INDEP_A is a negative control for protein inputs only.
- **Classifier:** separate L2-penalized logistic regressions on the saved representations, not the ProLM
  classification head.
- **Representations (13):**
  - genome: binary node states; node2vec patient means
  - protein: ProLM embeddings; 20 principal components; mean standardized abundance of 50 k-means protein modules;
    the 20 selected proteins
  - weighted concatenations: node2vec with ProLM, PCA, modules or the top 20; raw node states with the top 20
  - an unweighted concatenation of node2vec and the top 20
  - the average of node2vec and top-20 decision scores, each standardized by its training-set scores
- **Preprocessing on training patients only:** z-scoring, PCA, k-means modules and the absolute-Welch-t protein
  selection. Each block of a concatenation was scaled by 1/√(number of features).
- **Penalty:** chosen from nine values, 0.001–10 (log-spaced), by inner stratified five-fold cross-validation AUROC
  (scikit-learn `LogisticRegressionCV`, lbfgs, default tolerance), then refit on the full outer training set.
  Seed 20261214.
- **Reporting:** the mean and sample SD of the five test-fold AUROCs, not a pooled AUROC.

## Caveats

- **Tuning was not nested.** The penalty search held the outer-training features fixed: the protein selection,
  scaling and supervised ProLM encoders had already used the labels of the inner validation patients. Test patients
  were not used for any fitting.
- **Graph regions are cohort-derived.** Regions and nodes come from the whole cohort; only edge weights and filters
  used training patients. In each fold some test patients carried nodes with no training carriers (77/200 and 65/100
  patients across folds). This is not an inductive graph.
- **The SD is fold-to-fold variation, not precision.** Folds share training patients, so the SD understates the
  uncertainty of the mean. Some SUB2 test folds have only 2–7 positives.
- **The DOM result depends on regularization.** Adding selected proteins to node2vec lowered DOM AUROC at the
  penalties chosen here. In a later check with a common, strongly regularizing penalty, the combination matched or
  exceeded node2vec alone.
- **The SVM rows are not computed here.** They were supplied by Adriaan (coauthor), using a single split (trained on
  folds 0–3, tested on fold 4, 40 patients). They are given in `table4.csv` for provenance only, with four values
  unreported.
- **Permutation null not used.** The December 14 run also computed 200 global label shuffles of NULL_INDEP_A
  (`--n-perm 200`). They are not part of Table 4 and are not included here; the manuscript reports no permutation
  interval. The `--grouped` option was not used.

## Provenance and checks

- **Scorer version.** The December 14 run recorded script hash prefix `f8986ec7b98660ca`; that exact file was not
  preserved. `integration_table.py` is a slightly later version (SHA-256 `a0f4b1d196c671e5…`) that also contains the
  optional grouped arms. It reproduced `per_fold_auroc.csv`, `summary_auroc.csv` and the tracker diagnostics byte for
  byte on December 29, 2026.
- **Only change here:** line 28, `ROOT`, was an absolute local path and is now `Path(".")`. The copy in this folder
  has SHA-256 `ee295c29…`, and it also reproduced both result files byte for byte.
- **December 29 internal re-check.** All 715 fold AUROCs were recomputed independently from patient-level
  predictions. Two variants were also run: a common penalty (C=1) and refitting selection and scaling inside each
  inner split. In both, selected proteins beat ProLM for MOT1_A, MOT1_B and SUB2 at n=200, and combining modalities
  did not consistently beat the better single modality. That code is not included.

## Rerunning (only with the original synthetic inputs)

The inputs live outside this repository. From the ProGenome project root:

```bash
sha256sum -c path/to/synthtan_integration/input_sha256.txt
python path/to/synthtan_integration/integration_table.py --out <new folder> --jobs 1 --n-perm 0
cmp <new folder>/per_fold_auroc.csv path/to/synthtan_integration/results/per_fold_auroc.csv
```

This takes about two minutes on one CPU. The script also needs the simulator answer key. It reads the key only after
fitting, to write an optional tracker report that is not part of Table 4.
