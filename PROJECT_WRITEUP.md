# hERG Inhibition Prediction

## What I chose and why

I chose to build an educational hERG-inhibition prediction tool because cardiac
safety screening is a clear, practical chemistry problem and SMILES is an accessible
input format. I rejected a "treat every molecule as a lab fact" approach because
the goal is a research screen, not a clinical or laboratory conclusion. I also
rejected the first model rule I tried when its recall was too low for this project's
safety-oriented goal.

The project combines a clean Streamlit interface, RDKit molecular structure
processing, scaffold-disjoint data splits, out-of-fold model selection, molecular
fingerprints, descriptors, and a 600-tree class-balanced Random Forest.

## What worked

My baseline and final result use the same held-out 2,680-compound scaffold test
partition. The original classifier rule used a 0.5 threshold. The recall-first
project rule uses a training-selected threshold of 0.363303:

| Rule | Precision | Recall | False positives | False negatives |
|---|---:|---:|---:|---:|
| Baseline: 0.5 | 83.61% | 79.06% | 208 | 281 |
| Final: recall-first threshold | 73.82% | 90.76% | 432 | 124 |

The trade-off is deliberate: the final rule catches 157 more real blockers in the
inspected test partition, at the cost of 224 additional false alarms. The feature
study found Count Morgan plus six molecular descriptors to be the strongest
training-only OOF candidate at 72.60% precision and 90.03% pooled recall.

The app runs in English, Russian, and Armenian. It includes a searchable dataset,
manual SMILES entry, molecular drawings, a plain-language Morgan-fingerprint
example, calculated descriptors, metrics, and a project rubric page.

## What did not work

Descriptor ablation did not reveal a simple feature that alone solves hERG
prediction. Removing cLogP caused the largest precision drop in one-at-a-time
testing, while ring, aromatic-ring, and nitrogen-count extras slightly reduced
OOF precision compared with the binary fingerprint baseline.

A 285,545-compound post-hoc external TDC validation was much harder: precision
was 8.95% and recall 68.86% at the current threshold. This was not fresh
independent confirmation, and assay, prevalence, and population differences may
contribute. I would not claim that the Karim test performance generalizes.

The selected threshold is not a calibrated probability, and a better OOF result
does not prove that molecular features cause hERG activity. Hashing in Morgan
fingerprints can also combine distinct patterns.

## What I learned

The most important decision was to optimize the safety-oriented recall target
first and only then maximize precision. I changed the project objective during
the month after seeing that a high-precision rule missed too many blockers.

The weakest part is external generalization. The next step would be a fresh
scaffold-disjoint external dataset, model calibration or prevalence adjustment,
and an explicit false-negative-cost analysis. I would also record a clean demo
on the final app and rehearse within three minutes.

## Reproducibility

The complete code is in this Git repository. The README lists setup, training,
testing, feature-study, and app commands. The test suite contains 58 tests.
Raw data and trained artifacts are intentionally ignored by Git, while the README
documents how to obtain and place the dataset before training.
