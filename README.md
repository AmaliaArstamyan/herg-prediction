# hERG Inhibition Prediction

A research and educational pipeline for predicting hERG inhibition from SMILES,
with a Streamlit explorer and executed Jupyter notebooks in Armenian and English.

The current local demo uses **Random Forest with 600 trees**, Morgan fingerprints
(radius 2, 2048 bits), and six molecular descriptors. Model settings and the
classification threshold are selected using training scaffold cross-validation:
**maximize precision subject to at least 90% empirical pooled OOF recall**.

On the reserved 2,680-compound scaffold test set, the selected rule achieved
**73.82% precision, 90.76% recall, 432 false positives, and 124 false negatives**.
The threshold is **0.363303**. This test set has been inspected across successive
experiments; these results are descriptive, not new independent validation.
At this threshold, pooled training OOF precision was **72.20%** and recall was
**90.03%**.

The following comparison uses the same held-out test compounds and the same
600-tree model; only the decision rule changes:

| Decision rule | Precision | Recall | False positives | False negatives |
|---|---:|---:|---:|---:|
| Original classifier rule (0.5) | 83.61% | 79.06% | 208 | 281 |
| Selected threshold (0.363303) | 73.82% | 90.76% | 432 | 124 |

## Setup and run

The pinned dependencies target the project's Python 3.10 environment. The stack
includes pandas, NumPy, SciPy, Matplotlib, scikit-learn, RDKit, Streamlit, Jupyter,
PyArrow is pinned to a NumPy 1.x-compatible version for Streamlit's table
rendering. Docker packaging is implemented for the Streamlit app.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
make test
```

The raw CSV and trained artifacts are local files ignored by Git. Before training,
obtain the dataset described below and place it at `data/raw/herg_karim.csv`.
Setup, tests, training, and the live app were verified from a fresh copy of the
current working tree with ignored artifacts removed, after placing the dataset
at the documented path. This does not certify a clone of a particular Git commit
because the working tree has uncommitted changes. Python 3.10 was unavailable in
this environment, so the clean setup used Python 3.12.

On Windows PowerShell, use the virtual-environment executables directly (the
Makefile currently uses POSIX `.venv/bin` paths):

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Obtain the dataset from the source below and save it as data\raw\herg_karim.csv
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.train --tuning-search --model-selection precision_at_recall --min-recall 0.9 --threshold-policy recall --verbose
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\streamlit.exe run src\app.py
```

```bash
make train
make app
```

`make train` runs the five-candidate descriptor-tuning search with progress output,
selects the model and threshold on training OOF scores, evaluates the selected
model on test, then refits it on all rows and saves `models/herg_model.joblib`.
The app loads that file when available. Without it, molecular exploration still
works; without the CSV, manual SMILES entry remains available.

The English/Russian/Armenian interface has four pages: project overview,
model evaluation, feature-study results, and molecule exploration. The molecule
page has a searchable compound dropdown,
manual SMILES entry, molecular drawings, calculated properties, and predictions.
The displayed score is a model estimate.

The required one-page project write-up is in
[PROJECT_WRITEUP.md](PROJECT_WRITEUP.md).

## Training data and quality

The [Karim et al. hERG dataset](https://huggingface.co/datasets/jablonkagroup/herg_karim_et_al)
contains 13,445 local rows with these columns:

| Column | Meaning |
|---|---|
| `compound_id` | Source compound identifier |
| `smiles` | Molecular structure |
| `label` | 1 = inhibitor; 0 = non-inhibitor |
| `source_split` | Original source partition, retained for reference |

EDA found no missing values, invalid/empty molecular structures, repeated raw or
canonical SMILES, or conflicting canonical-structure labels. Labels are nearly
balanced: **6,727 non-inhibitors and 6,718 inhibitors**. Canonicalization is not
full salt, protonation, or tautomer standardization.

Our pipeline creates its own scaffold partitions rather than using `source_split`.
Murcko scaffold keys keep the same scaffold in one partition. For acyclic
molecules, the key uses the complete canonical structure. Different keys can
still represent chemically similar molecules.

The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Attribute it to Karim et al. and cite:

> Karim, A., Lee, M., Balle, T., & Sattar, A. (2021). CardioTox net: a robust
> predictor for hERG channel blockade based on deep learning meta-feature
> ensembles. *Journal of Cheminformatics, 13*, 60.
> https://doi.org/10.1186/s13321-021-00541-z

## Notebooks

All **14 notebooks** include saved outputs, charts, and explanations. Open one in
VS Code, select `.venv/bin/python` as the kernel, and use **Run All** or
**Shift + Enter**. Saved results can be viewed without rerunning training.

```bash
.venv/bin/python -m jupyter notebook notebooks/01_data_exploration.ipynb
```

## Docker

Build and run the app container:

```bash
docker compose up --build
```

Open `http://localhost:8501`. The compose file mounts `data/` and `models/`
read-only, so a local dataset and trained artifact remain outside the image.
Before model predictions are available, place
`data/raw/herg_karim.csv` and `models/herg_model.joblib` in those directories.
Without the model artifact, molecular drawings and descriptor calculations still
work, while the project overview and model pages explain that the artifact is
missing.

Stop the container and remove its temporary resources:

```bash
docker compose down
```

| Analysis | Armenian | English |
|---|---|---|
| Data quality, class balance, descriptors, correlations, scaffold drawings | [01](notebooks/01_data_exploration.ipynb) | [01 EN](notebooks/01_data_exploration_en.ipynb) |
| Confusion matrices, PR/ROC, score distributions, error examples | [02](notebooks/02_model_error_analysis.ipynb) | [02 EN](notebooks/02_model_error_analysis_en.ipynb) |
| Maximum-F1 threshold selection | [03](notebooks/03_threshold_selection.ipynb) | [03 EN](notebooks/03_threshold_selection_en.ipynb) |
| Precision target versus the original and F1 rules | [04](notebooks/04_precision_policy.ipynb) | [04 EN](notebooks/04_precision_policy_en.ipynb) |
| Five fingerprint-only model candidates | [05](notebooks/05_model_improvement.ipynb) | [05 EN](notebooks/05_model_improvement_en.ipynb) |
| Model family versus molecular representation | [06](notebooks/06_model_vs_representation.ipynb) | [06 EN](notebooks/06_model_vs_representation_en.ipynb) |
| Descriptor-model tuning and changed molecular predictions | [07](notebooks/07_descriptor_tuning.ipynb) | [07 EN](notebooks/07_descriptor_tuning_en.ipynb) |

Notebook 01 describes the full dataset; it is not a basis for selecting model
settings against test. Notebooks 02–04 prefer the saved original precision-model
snapshot when present, so later app updates preserve their historical comparisons.
Notebooks 05–07 require the historical artifacts listed below to rerun.

## Evaluation and decision policy

Training reserves a scaffold test partition and constructs up to five
`StratifiedGroupKFold` folds on the remaining rows. The number of folds is reduced
if needed so both classes occur in each training and validation fold. Each
training row receives one **out-of-fold (OOF)** score from a model that did not
train on that row or its scaffold.

For the current recipe, each candidate gets the threshold maximizing pooled OOF
precision subject to recall >= 90%. Model selection then maximizes that
precision; ties prefer higher recall, mean CV AP, then model name. Threshold
ties prefer higher recall, then the higher threshold. Infeasible targets raise
an error instead of being silently relaxed. Predictions use
`score >= decision_threshold`. The 90% target is an empirical training OOF
objective, not a guarantee on each fold or future compounds.

Only the selected model is evaluated on test, using the already fixed threshold.
Original-rule and selected-threshold results are retained separately. Afterward,
the model is refitted on all 13,445 rows for the demo.

AUPRC in this project means scikit-learn **Average Precision (AP)**, not
trapezoidal integration. AP and ROC-AUC depend on scores; changing only the
threshold does not change them. Precision, recall, F1, and confusion counts can
change. Maximizing F1 does not necessarily minimize total mistakes.

### Historical experiments

The following comparisons used the former precision-first objective or other
earlier model rules. They remain useful as historical experiments, but are not
the current operating policy.

The following are **test** results; model/threshold choices used training OOF data.

| Model and rule | Precision | Recall | FP | FN |
|---|---:|---:|---:|---:|
| Original fingerprint RF, classifier rule | 84.36% | 76.75% | 191 | 312 |
| Original RF, maximum-OOF-F1 threshold | 77.99% | 83.68% | 317 | 219 |
| Original RF, precision-target threshold | 91.42% | 57.97% | 73 | 564 |
| Expanded fingerprint search: Extra Trees | 91.52% | 57.90% | 72 | 565 |
| RF + descriptors, 300 trees | 90.59% | 64.53% | 90 | 476 |
| **RF + descriptors, 600 trees — former 90% precision rule** | **91.40%** | **64.98%** | **82** | **470** |

The expanded fingerprint search added RF/Extra Trees variants considering 20% of
features per split. It did not reduce missed inhibitors and was not activated.

The representation experiment held settings and splits fixed: OOF recall at the
90% precision target was **53.42%** for fingerprint RF, **49.48%** for RBF SVM,
and **58.71%** for descriptor RF. Adding descriptors helped at these settings;
this does not establish that all SVMs perform worse. SVM used C=1, gamma=scale,
and balanced class weights. Its score is a sigmoid-transformed decision margin,
not a calibrated probability; fingerprint-only pipelines discard the descriptors.

The final tuning search compared descriptor RF with 300/600 trees, minimum leaf
size 2, 5% of features per split, and descriptor Extra Trees with 600 trees.
The 600-tree RF won under the former precision-first rule with **59.10% OOF recall and 90.00% OOF precision**. Relative
to descriptor RF with 300 trees, test FN decreased by 6 and FP decreased by 8:
a small observed improvement, not a statistically established gain.

### Feature study: recall-first selection

`python -m src.feature_study` compares feature representations with the saved
scaffold split and the same five training-only OOF folds. The model stays fixed
at a 600-tree balanced Random Forest. For each candidate, the threshold is
selected to reach at least **90% pooled training OOF recall**, then maximize
precision. Candidates are ranked by OOF precision, mean fold AP, then recall.
This is a pooled target: recall in an individual fold or on future compounds
is not guaranteed to reach 90%.

The current study reuses the saved OOF scores only when explicitly requested
with `--reuse-oof`; otherwise it recomputes them. Only the OOF-selected
configuration is evaluated on the held-out test set. Earlier project
experiments have inspected this test set, so its results are descriptive rather
than new independent validation.

#### Published reference and target choice

Karim et al.'s CardioTox net paper reports its best internal 10-fold CV ensemble
at ROC-AUC **0.930**, precision (PPV) **0.871**, recall (sensitivity) **0.864**,
and MCC **0.720** (Table 3). On three external test sets, its precision varied
from **0.113** to **0.893**, and recall from **0.794** to **0.909** (Table 4).
These results show that published performance depends on the metric and
evaluation set; a generic 0.70 target alone does not define a useful benchmark.
However, the paper's stepwise/random CV and external evaluation are not directly
comparable to this project's scaffold CV. The published values are context, not
a head-to-head pass/fail target. See [Karim et al. (2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8365955/).

| Training-only OOF features | Precision | Recall | Threshold |
|---|---:|---:|---:|
| Six molecular descriptors only | 62.52% | 90.03% | 0.295000 |
| Binary Morgan fingerprint only | 69.47% | 90.01% | 0.349497 |
| Binary Morgan + six descriptors | 72.20% | 90.03% | 0.363303 |
| Binary Morgan + six descriptors + ring, aromatic-ring, and nitrogen counts | 71.89% | 90.01% | 0.360000 |
| **Count Morgan + six descriptors** | **72.60%** | **90.03%** | **0.360418** |

Across all 11 candidates that reached the target, pooled OOF recall was
90.01–90.12%; precision ranged from 62.52% to 72.60%. Combining fingerprints
and descriptors outperformed either representation alone by OOF precision.
Removing cLogP had the largest one-at-a-time precision cost: **72.20% to
71.13%** at the recall target. Adding ring, aromatic-ring, and nitrogen counts
did not improve on the binary baseline (71.89% vs. 72.20%). These are
model-specific comparisons, not evidence that the features cause hERG activity.

Count Morgan replaces binary feature presence with hashed Morgan feature
occurrence counts. It ranked first on training OOF (72.60% precision, 90.03%
recall; 536 false negatives) versus 72.20% precision and 90.03% recall for the
binary baseline. Its fold recall ranged from **89.1% to 91.5%**; the binary
baseline ranged from **89.1% to 91.8%**, illustrating why pooled recall does
not guarantee the target in each fold.

On the previously inspected held-out test set, Count Morgan achieved **74.42%
precision and 90.83% recall** (419 false positives, 123 false negatives).
The binary baseline scored **73.82% precision and 90.76% recall** (432 false
positives, 124 false negatives). This small observed difference is descriptive:
the test set has informed earlier experiments, so it is not independent
confirmation or evidence that the gain is larger than noise. Further validation
requires fresh external data. Results are saved to
`data/processed/feature_study.json` and per-compound OOF scores to
`data/processed/feature_study_oof.csv`.

For the current saved selected-threshold test result: AP **0.9015**, ROC-AUC **0.8957**,
balanced accuracy **0.7924**, F1 **0.8142**, MCC **0.6010**; TN **906**, TP **1,218**.

## Reproduce experiments and artifacts

`make train` is equivalent to:

```bash
.venv/bin/python -m src.train --tuning-search --model-selection precision_at_recall --min-recall 0.9 --threshold-policy recall --verbose
```

Reproduce the feature study using the existing dataset and saved split/model
artifact:

```bash
.venv/bin/python -m src.feature_study
```

The low-level CLI keeps the original classifier search for compatibility.
`--model-selection auto` pairs the recall policy with precision-at-recall
selection, the precision policy with recall-at-precision selection, and the F1
policy with mean CV AP. Search modes are mutually exclusive. Use `--cv-folds`,
`--test-size`, `--smiles-column`, and `--label-column` as needed; changing splits
or data changes the reported experiment.

To recreate all snapshots required by notebooks 02–07, run in order:

```bash
# Original fingerprint-only precision model: notebooks 02–06.
.venv/bin/python -m src.train --baseline-search --model-selection auprc \
  --model-path models/herg_precision_baseline.joblib

# Earlier five-model fingerprint experiment: notebook 05.
.venv/bin/python -m src.train --expanded-search --model-selection recall_at_precision \
  --model-path models/herg_candidate.joblib

# RF/SVM/descriptor comparison: notebook 06, and the control for notebook 07.
.venv/bin/python -m src.train --representation-search --model-selection recall_at_precision \
  --model-path models/herg_representation_candidate.joblib
cp models/herg_representation_candidate.joblib models/herg_descriptor_baseline.joblib

# Final tuning experiment: notebook 07, then activate for the demo.
.venv/bin/python -m src.train --tuning-search --model-selection recall_at_precision \
  --model-path models/herg_tuned_candidate.joblib --verbose
cp models/herg_tuned_candidate.joblib models/herg_model.joblib
```

To reselect only the current model's threshold from saved OOF scores:

```bash
.venv/bin/python -m src.train --reselect-threshold --threshold-policy recall --min-recall 0.9
# Alternative objective, without rerunning model selection:
.venv/bin/python -m src.train --reselect-threshold --threshold-policy f1
```

F1 threshold ties prefer the value closest to 0.5, then the higher threshold.
Recall-policy reselection also checks the saved candidate OOF scores and fails
if the selected model differs from the saved model; retrain with
`--model-selection precision_at_recall` in that case.

Artifacts store candidate OOF scores, selected OOF rows/folds/scaffolds, training
indices, seed, dataset SHA-256, feature/scoring metadata, selected threshold, and
test scores captured **before** the all-data refit. Original-rule results remain
in `test_metrics`, `test_confusion`, and `test_predictions.prediction`; the active
rule uses `threshold_test_metrics`, `threshold_test_confusion`, and
`test_predictions.threshold_prediction`. Artifact writes replace the old file
only after a complete write, so readers cannot load a partially written model.

Training and inference share `molecular_features` and `inhibition_scores`.
Descriptor models use 2,054 columns: 2,048 fingerprint bits followed by molecular
weight, cLogP, TPSA, hydrogen-bond donors, hydrogen-bond acceptors, and rotatable
bonds. Older fingerprint-only artifacts remain supported.

## Validation and limitations

`python -m pytest -q`: **59 passed** in the current local Python 3.12 environment.
Tests cover molecular features, partition separation,
OOF-only policy selection, infeasible targets, model-selection objectives,
artifact persistence and failed writes, inference with both feature schemas,
and Streamlit interaction/language switching. Of 14 notebooks, 13 have saved
outputs without cell errors; Armenian notebook 07 has a saved `FileNotFoundError`
when the ignored historical
comparison artifacts are absent. Dependency deprecation warnings remain.

The same CV results select models and thresholds, so the OOF optimum is not an
independent performance estimate. Test results have been repeatedly inspected;
confirmation requires new independent data. The empirical 90% recall target
is not a guarantee on new compounds. Full-data refitting can shift scores, and
predictions for dataset compounds in the demo are not held-out evaluations.

Higher precision does not make dataset labels more accurate or prove safety.
This project is for educational and research purposes; predictions do not
replace experimental validation or professional medical assessment. Docker
packaging provides an application environment; it does not add experimental
validation or data.

## External validation

The frozen model is also evaluated on TDC's hERG Central data, a separate
assay collection. The runner checks the documented label rule
(`hERG_inhib = 1` when `hERG_at_10uM < -50`), confirms the training-data hash
matches the saved model, and reuses the saved threshold without fitting or
threshold selection on external labels.

Download the TDC `herg_central.tab` file to
`data/raw/downloaded/herg_central.tab`, then run:

```powershell
.\.venv\Scripts\python.exe -m src.external_validation
```

The report is written to the ignored `data/processed` directory. It reports
two cohorts: structures not seen exactly in training, and the stricter subset
whose Murcko scaffolds were also absent from training. Duplicate structures
and exact training-structure overlaps are audited; precision and recall
confidence intervals resample scaffold groups. TDC lists the dataset license
as unspecified, so the raw dataset is not redistributed here.

On the **285,545-compound scaffold-disjoint cohort** (4.56% positive
prevalence), the current threshold of **0.363303** produced **8.95% precision**
(scaffold-bootstrap 95% CI 8.66%–9.26%), **68.86% recall** (67.73%–70.02%),
**0.1510 Average Precision**, and **0.7455 ROC-AUC**. It found 8,966
inhibitors, generated 91,202 false positives, and missed 4,055 inhibitors.
For comparison, at the former **0.642487** threshold this same cohort had
25.62% precision, 13.19% recall, 4,987 false positives, and 11,303 false
negatives. The current external calculation is post-hoc: this cohort had been
inspected during the prior validation, so it is not fresh independent
confirmation. Average Precision remains above the prevalence baseline, but
results are substantially lower than on Karim's scaffold test. Assay and
population differences may contribute; this analysis does not identify a cause.

The Karim training set is nearly balanced (49.97% positive), unlike this
external cohort. This prevalence shift can reduce precision, but cannot by
itself explain the full performance gap. By TDC assay-value bands at the
current threshold, recall was 74.63% for values <= -80, 70.98% for
(-80, -60], and 64.35% for (-60, -50). For negatives, the false-positive
rate was 57.91% in [-50, -40), 40.07% in [-40, 0), and 27.62% at >= 0.
These are descriptive post-hoc diagnostics, not causes or threshold-tuning
results.

Of the **155 exact structures shared** between the source datasets, labels
agreed for **126 (81.29%)** and differed for 29. These compounds were excluded
from external scoring. The disagreement indicates that labels are not fully
interchangeable, but this small overlap does not establish why they differ or
explain all external errors.

This is external validation, not proof of clinical or experimental
performance: hERG Central labels and assays may differ from the Karim training
data, and the strongly imbalanced external prevalence affects precision.
