from pathlib import Path
from html import escape

import json
import joblib
import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import Draw

from src.molecules import (
    calculate_descriptors,
    molecular_features,
    parse_smiles,
)
from src.modeling import inhibition_scores

MODEL_PATH = Path(__file__).resolve().parents[1] / "models/herg_model.joblib"
DATASET_PATH = Path(__file__).resolve().parents[1] / "data/raw/herg_karim.csv"
FEATURE_STUDY_PATH = (
    Path(__file__).resolve().parents[1] / "data/processed/feature_study.json"
)


@st.cache_resource
def load_model(path: str, modified_at: float) -> dict:
    return joblib.load(path)


@st.cache_data
def load_compounds(path: str, modified_at: float) -> pd.DataFrame:
    compounds = pd.read_csv(path)
    return compounds.sort_values(
        "smiles", key=lambda column: column.str.lower(), kind="stable"
    ).reset_index(drop=True)


@st.cache_data
def load_feature_study(path: str, modified_at: float) -> dict:
    with Path(path).open(encoding="utf-8") as study_file:
        return json.load(study_file)


st.set_page_config(page_title="hERG Compound Explorer", layout="wide")
language_options = ("🇬🇧 English", "🇷🇺 Русский", "🇦🇲 Հայերեն")
language_query_values = {
    "🇬🇧 English": "en",
    "🇷🇺 Русский": "ru",
    "🇦🇲 Հայերեն": "hy",
}


def persist_language_selection() -> None:
    selected_language = st.session_state["language_flag"]
    st.query_params["lang"] = language_query_values[selected_language]


query_language = st.query_params.get("lang", "en")
initial_language = {
    query_value: option
    for option, query_value in language_query_values.items()
}.get(query_language, language_options[0])
_, language_column = st.columns([12, 2])
with language_column:
    language_option = st.selectbox(
        "Language / Язык",
        language_options,
        index=language_options.index(initial_language),
        label_visibility="collapsed",
        help="English / Русский / Հայերեն",
        key="language_flag",
        on_change=persist_language_selection,
    )
if "lang" not in st.query_params:
    st.query_params["lang"] = language_query_values[language_option]
language = {
    "🇬🇧 English": "English",
    "🇷🇺 Русский": "Русский",
    "🇦🇲 Հայերեն": "Հայերեն",
}[language_option]
compounds = (
    load_compounds(str(DATASET_PATH), DATASET_PATH.stat().st_mtime)
    if DATASET_PATH.is_file()
    else None
)

translations = {
    "English": {
        "title": "hERG Inhibition Prediction",
        "page_navigation": "Application page",
        "evaluation_page": "Model evaluation",
        "feature_page": "Feature study",
        "assessment_page": "About the project",
        "molecule_page": "Choose a molecule",
        "workflow_cards": [
            ("⚗️", "1. Chemical compound input", "SMILES text format"),
            (
                "⚛️",
                "2. Chemical structure analysis",
                "Morgan fingerprints and 6 descriptors",
            ),
            ("🧠", "3. Machine-learning model", "Random Forest · 600 trees"),
        ],
        "workflow_threshold": "Decision threshold: {threshold:.6f}",
        "workflow_outcomes": [
            ("✓", "Inhibitor", "Predicted as a possible blocker", "positive"),
            ("⊖", "Non-inhibitor", "Predicted as a non-blocker", "negative"),
        ],
        "assessment_diagrams": {
            "dataset": {
                "kind": "stats",
                "items": [
                    ("13,445", "Molecules", "The full dataset"),
                    ("6,727", "Non-inhibitors", "Label 0"),
                    ("6,718", "Inhibitors", "Label 1"),
                ],
            },
            "evaluation": {
                "kind": "split",
                "total": ("13,445", "All dataset molecules"),
                "branches": [
                    ("10,765", "Development", "Up to 5 StratifiedGroupKFold folds"),
                    ("2,680", "Held-out test", "Used for final measurement"),
                ],
                "note": "Related Murcko scaffolds stay together. The test set was viewed during earlier experiments.",
            },
            "threshold": {
                "kind": "flow",
                "items": [
                    ("Training OOF scores", "Each training molecule is scored by a model that did not train on it."),
                    ("Choose the rule", "Reach at least 90% pooled recall, then maximize precision."),
                    ("Freeze threshold", "{threshold:.6f}; selected using training OOF only."),
                    ("Evaluate once", "Apply the fixed rule to the held-out test set."),
                ],
            },
            "results": {
                "kind": "stats",
                "items": [
                    ("73.82%", "Precision", "Of predicted blockers, how many were correct"),
                    ("90.76%", "Recall", "Of all blockers, how many were found"),
                    ("432", "False alarms", "Non-blockers predicted as blockers"),
                    ("124", "Missed blockers", "Blockers predicted as non-blockers"),
                ],
            },
            "features": {
                "kind": "bars",
                "note": "Feature study: OOF precision at pooled recall ≥90%",
                "maximum": 80,
                "items": [
                    ("Six descriptors only", 62.52),
                    ("Morgan fingerprint only", 69.47),
                    ("Morgan + six descriptors", 72.20),
                    ("Morgan + descriptors + three counts", 71.89),
                    ("Count Morgan + six descriptors", 72.60),
                ],
            },
            "external_validation": {
                "kind": "stats",
                "items": [
                    ("285,545", "Scaffold-disjoint", "13,021 inhibitors · 4.56% prevalence"),
                    ("8.95%", "Precision at current threshold", "Post-hoc; 95% CI: 8.66%–9.26%"),
                    ("68.86%", "Recall at current threshold", "Post-hoc; 95% CI: 67.73%–70.02%"),
                    ("0.7455", "ROC-AUC", "Average Precision: 0.1510"),
                    ("126 / 155", "Exact-label matches", "29 shared structures had different labels"),
                ],
            },
            "external_diagnosis": {
                "kind": "table",
                "columns": ["External assay-value interval", "Compounds", "Observed rate"],
                "items": [
                    ("≤ -80 (positive)", "682", "74.63% captured"),
                    ("(-80, -60] (positive)", "7,798", "70.98% captured"),
                    ("(-60, -50) (positive)", "4,541", "64.35% captured"),
                    ("[-50, -40) (negative)", "6,299", "57.91% false positive"),
                    ("[-40, 0) (negative)", "112,551", "40.07% false positive"),
                    ("≥ 0 (negative)", "153,674", "27.62% false positive"),
                ],
            },
            "glossary": {
                "kind": "glossary",
                "items": [
                    ("SMILES", "A text shorthand for writing a molecule's structure."),
                    ("Fingerprint", "A list of numbers marking which small structural patterns appear in a molecule."),
                    ("Descriptor", "A simple number describing a property, such as mass or lipophilicity."),
                    ("Scaffold", "The molecule's main framework; related frameworks are kept in the same data split."),
                    ("OOF score", "A training score made when that molecule was left out of the model's training."),
                    ("Threshold", "The score cut-off used to decide inhibitor or non-inhibitor."),
                    ("Precision", "Among molecules called blockers, the fraction that really are blockers."),
                    ("Recall", "Among all real blockers, the fraction the model finds."),
                    ("Ablation", "Remove one feature and see how the model's result changes; this shows association, not cause."),
                    ("Average Precision", "A summary of how well the model ranks blockers ahead of non-blockers across cut-offs."),
                    ("ROC-AUC", "How often a blocker receives a higher score than a non-blocker across cut-offs."),
                    ("F1-score", "A single score that balances precision and recall."),
                    ("MCC", "A balanced summary of correct and incorrect predictions, from -1 to 1."),
                    ("Balanced accuracy", "The average of how often each class is correctly recognized."),
                ],
            },
        },
        "structure_explorer": {
            "title": "Explore a molecule's structure",
            "intro": (
                "This aminophenol molecule is an illustration, not a dataset "
                "example or a model prediction. Select an atom and radius to "
                "see the local Morgan neighborhood highlighted."
            ),
            "groups_note": (
                "In this example, N is nitrogen in an amino group (–NH₂), O "
                "is oxygen in a hydroxyl group (–OH), and the hexagon is an "
                "aromatic carbon ring. The implicit hydrogens are not drawn."
            ),
            "atom_select": "Atom index to explore",
            "radius_select": "Morgan radius",
            "atom_names": {"N": "N — nitrogen", "O": "O — oxygen", "C": "C — carbon"},
            "selected_atom_note": "Selected: {index} — {atom}",
            "radius_names": {
                0: "0 — atom itself",
                1: "1 — one bond away",
                2: "2 — two bonds away",
            },
            "environment_caption": (
                "Orange marks the selected center atom; blue marks the "
                "neighbors included at radius {radius}. Atom numbers are "
                "shown beside the structure."
            ),
            "bit_summary": (
                "Matching hashed Morgan bit(s): **{bits}** · Binary Morgan "
                "marks each bit as present (1); Count Morgan stores a hashed "
                "occurrence count ({count}) for the selected bit."
            ),
            "hash_note": (
                "The full model uses 2,048 fingerprint positions. Hashing can "
                "place different patterns in the same position, so a Count "
                "Morgan value is not always an exact count of one chemical group."
            ),
            "interpretation_note": (
                "The highlight explains the encoding only; it does not show "
                "that these atoms cause hERG inhibition or drove the model's prediction."
            ),
            "descriptor_title": "Six whole-molecule descriptors",
            "descriptor_intro": (
                "These values describe the entire example molecule, not just "
                "the highlighted fragment. They are calculated estimates, "
                "not laboratory measurements."
            ),
        },
        "assessment_content": """## 1. What is this project?

**hERG Inhibition Prediction** is a machine-learning project that estimates from a molecule's SMILES structure whether it may inhibit the hERG ion channel. The channel contributes to the regulation of electrical signals in heart cells, so its inhibition is an important safety question in drug research. This app is an early research screen, not a laboratory measurement or medical conclusion.

## 2. How does it work?

<!-- workflow_diagram -->

**Step 2 in brief:** RDKit turns the parsed SMILES into a molecular structure, then calculates both the Morgan fingerprint and six descriptors. These numeric features are passed to the model.

<!-- molecule_concepts -->

## 3. Dataset

I used the hERG dataset published with Karim et al. ([dataset](https://huggingface.co/datasets/jablonkagroup/herg_karim_et_al)). Each record has a `compound_id`, `smiles`, binary `label`, and original `source_split` field.

<!-- assessment:dataset -->

Before modeling, I checked missing values, invalid or empty SMILES, duplicate structures, and conflicting labels; those checks found no issues. Canonical SMILES comparison is not full salt, protonation, or tautomer standardization.

## 4. How is molecular structure represented?

The model combines:

- **Morgan fingerprint:** radius 2, 2,048 bits, encoding local structural patterns.
- **Six descriptors:** Molecular Weight, cLogP, TPSA, H-bond Donors, H-bond Acceptors, and Rotatable Bonds.

That gives **2,054 input features**. These descriptors summarize molecular structure; they do not prove biological causation.

## 5. Model choice

I compared Random Forest, Extra Trees, and Support Vector Machine (SVM) approaches and multiple feature representations. The current demo uses a **class-balanced Random Forest with 600 trees**. It is the selected option among the configurations tested, not a claim that Random Forest is always best.

As an analogy, imagine 600 decision trees each assessing the molecule, with their votes combined into one prediction. They are trees, not independent human experts.

## 6. Evaluation design

I used a scaffold-based split so the same Murcko scaffold does not cross between development and held-out test data. This reduces the risk that close structural relatives make evaluation overly optimistic. Each OOF score is produced by a fold model that did not train on that compound or its scaffold.

<!-- assessment:evaluation -->

The test set has been inspected during earlier experiments, so these results are descriptive and not fresh independent validation.

## 7. Threshold choice

The current operating goal is **at least 90% recall on pooled training OOF predictions, then maximize precision**. At the selected threshold, training OOF precision was **72.20%** and recall was **90.03%**. The threshold is chosen using training OOF only. This is a project-specific choice, not a universal scientific standard, and is not guaranteed for every fold or future molecules. Finding more inhibitors generally increases false alarms.

<!-- assessment:threshold -->

## 8. Held-out results

<!-- assessment:results -->

At the selected threshold, the model identified 90.76% of held-out inhibitors, with 73.82% precision. The 124 false negatives are real inhibitors missed at this threshold. Demo predictions use a model refitted on all data and are not held-out test results.

Other test metrics: **Average Precision 0.9015**, **ROC-AUC 0.8957**, **F1-score 0.8142**, **MCC 0.6010**, and **balanced accuracy 0.7924**. Precision is the fraction of model-positive compounds that were inhibitors; it is not overall accuracy.

## 9. Feature experiments and what mattered most

The current feature study selects each candidate's threshold to reach at least 90% pooled training OOF recall, then maximize precision. Count Morgan ranked first on OOF (**72.60% precision, 90.03% recall**) versus the binary baseline (**72.20%, 90.03%**). Removing cLogP caused the largest one-at-a-time precision drop, from 72.20% to 71.13%.

<!-- assessment:features -->

On the previously inspected held-out test set, Count Morgan scored **74.42% precision and 90.83% recall** (419 false positives, 123 false negatives), versus **73.82% and 90.76%** for the binary baseline (432 false positives, 124 false negatives). This small difference is descriptive, not independent confirmation or evidence that the gain is larger than noise. Count Morgan remains a candidate for fresh external validation, not a proven upgrade.

## 10. Work built around the project

- **14 Jupyter notebooks** for data exploration, model and feature comparisons, threshold selection, and error analysis.
- **Streamlit app** in Armenian, English, and Russian for SMILES input, structure visualization, calculated properties, and prediction.
- **57 automated tests** for data processing, modeling, persistence, and app behavior.

## 11. External validation: TDC hERG Central

The frozen model was evaluated retrospectively on **306,893** source records from a separate hERG Central assay collection. The documented positive label is `hERG_at_10uM < -50`. Invalid structures and conflicting labels were checked; **14 duplicate structures** and **155 exact structures also present in Karim training data** were removed. The main result below is the stricter set with no shared Murcko scaffold with training. At the current **0.363303** threshold, this previously inspected external cohort has **8.95% precision** and **68.86% recall**. This is a post-hoc recalculation, not fresh independent confirmation of the current policy.

<!-- assessment:external_validation -->

On the scaffold-disjoint set, the current threshold found **8,966** inhibitors, raised **91,202 false alarms**, and missed **4,055** inhibitors. Its precision is **8.95%** (scaffold-bootstrap 95% CI 8.66%–9.26%) and recall is **68.86%** (67.73%–70.02%). Average Precision (**0.1510**) is above the 4.56% positive prevalence, and ROC-AUC is **0.7455**; both ranking metrics are unchanged by the threshold. Under the former **0.642487** threshold, the same cohort had **25.62% precision** and **13.19% recall**, with fewer false alarms but many more missed inhibitors. A different assay and class prevalence may contribute; this retrospective comparison does not establish the cause.

The training set is nearly balanced (**49.97% inhibitors**), while only **4.56%** of this external cohort is positive. This base-rate shift can substantially reduce precision, but it does not by itself explain the performance gap. The external cohort has already been examined, so these updated-threshold results should be treated as post-hoc diagnostics.

For the **155 exact structures** shared between the two source datasets, labels agreed in **126 cases (81.29%)** and differed in **29**. These shared structures were excluded from external scoring. The disagreement is evidence that labels are not fully interchangeable across the datasets, but this small overlap cannot explain all errors or establish why labels differ.

At the current threshold, the model captured **74.63%** of positives in the `≤ -80` assay-value band, **70.98%** in `(-80, -60]`, and **64.35%** in `(-60, -50)`. The false-positive rate among negatives was **57.91%** in `[-50, -40)`, **40.07%** in `[-40, 0)`, and **27.62%** at `≥ 0`. These high false-positive rates show the recall/precision trade-off at this cutoff.

<!-- assessment:external_diagnosis -->

For comparison, the exact-structure-novel set (which may share scaffolds with training) had **306,724** molecules, **8.98% precision**, **68.72% recall**, **0.1526 Average Precision**, and **0.7505 ROC-AUC** at the current threshold. TDC reports the dataset license as unspecified; it is not redistributed with the project. This retrospective benchmark does not establish clinical or experimental performance.

## Terms in plain language

<!-- assessment:glossary -->

**Summary:** the project builds and evaluates a structure-based hERG screening tool, with a current training-OOF goal of recall ≥90% and maximum precision at that target. Removing cLogP had the largest precision impact among the tested descriptor ablations, but that is a model-specific observation, not a causal chemistry conclusion. At the current cutoff, external recall rises while precision falls sharply; this post-hoc check uses a cohort inspected earlier and is not independent confirmation. Further independent assay data are needed.""",
        "intro": (
            "Explore a molecule from its SMILES string and, after training, "
            "get an hERG inhibition prediction."
        ),
        "notice": (
            "This educational model is not a substitute for experimental "
            "validation or medical assessment."
        ),
        "model_ready": "A trained hERG model is ready.",
        "evaluation_title": "Model evaluation (held-out scaffold test set)",
        "evaluation_intro": (
            "The model is checked on compounds kept separate from model "
            "selection. Related molecular scaffolds stay in the same split."
        ),
        "split_summary": (
            "Development set: {train_size:,} compounds · Final test set: "
            "{test_size:,} compounds · Training-only cross-validation: "
            "{folds} folds"
        ),
        "results_title": "Final test results at the selected threshold",
        "ap_help": (
            "Average Precision summarizes how well the model ranks inhibitors "
            "above non-inhibitors across decision thresholds. Higher is better."
        ),
        "roc_help": (
            "ROC-AUC measures how well the model ranks an inhibitor above a "
            "non-inhibitor across thresholds. 0.5 is chance-level; 1.0 is ideal."
        ),
        "precision_help": (
            "Of the compounds predicted as inhibitors, the share that really "
            "are inhibitors in this test set."
        ),
        "recall_help": (
            "Of all actual inhibitors in this test set, the share the model "
            "identified."
        ),
        "confusion_title": "What happened on the test set",
        "confusion_intro": (
            "Counts below compare the classifier's default rule with the "
            "chosen threshold. A false negative is an inhibitor the model missed."
        ),
        "default_rule": "Default rule",
        "selected_rule": "Chosen threshold",
        "presenter_notes": "Presenter notes",
        "presenter_script": (
            "Suggested explanation: “We kept {test_size:,} scaffold-separated "
            "compounds aside for a final check. The threshold was chosen using "
            "training data only. On the held-out test set, {precision:.1%} of "
            "compounds flagged by the model were inhibitors; it identified "
            "{recall:.1%} of all inhibitors. At this setting it missed "
            "{false_negatives:,} inhibitors.”"
        ),
        "presenter_caveat": (
            "Important: the reported test results are from the held-out "
            "evaluation. For the interactive demo, the saved model is then "
            "refitted on the full dataset, so predictions for listed dataset "
            "compounds are not independent test results. A model score is not "
            "a lab measurement or a clinical conclusion."
        ),
        "technical_details": "Technical details and model comparisons",
        "feature_study_title": "What information helps find hERG blockers?",
        "feature_study_intro": (
            "We compared 11 ways of describing the same molecules to the model. "
            "The goal: find at least 90 out of every 100 known blockers in the "
            "training checks, then make as few incorrect alerts as possible. "
            "The model itself stayed the same: a Random Forest with 600 trees."
        ),
        "feature_study_note": (
            "The 90% goal is measured across all five training checks together; "
            "a single check can be below 90%. The separate test set was seen in "
            "earlier experiments, so its result is informative but not "
            "independent confirmation."
        ),
        "feature_study_terms_title": "Plain-language guide to the terms",
        "feature_study_glossary": (
            "- **Feature:** a piece of information about a molecule that the "
            "model uses to make its prediction.\n"
            "- **Fingerprint:** think of a checklist of small shapes in a "
            "molecule. Morgan makes this checklist by looking at each atom "
            "and its nearby atoms. The model gets numbers instead of the "
            "drawing.\n"
            "- **Binary Morgan:** a yes/no checklist. If a shape appears once "
            "or more, it is marked 1; if it is absent, 0. Repeating the same "
            "shape does not change the mark.\n"
            "- **Count Morgan:** uses the same kind of checklist, but records "
            "how many times each shape appears. For example, a shape seen "
            "three times is recorded as 3, not just 1.\n"
            "- **Six molecular properties (descriptors):** calculated values "
            "for molecular weight, cLogP (oil- vs water-liking), TPSA (polar "
            "surface area), hydrogen-bond donors, hydrogen-bond acceptors, "
            "and rotatable bonds.\n"
            "- **Recall:** out of all the real blockers, the share the model "
            "finds. Here we aimed for at least 90% in the combined training "
            "checks.\n"
            "- **Precision:** out of the compounds flagged as blockers, the "
            "share that really are blockers. Higher precision means fewer "
            "incorrect alerts.\n"
            "- **OOF check:** a training-only practice test. Each molecule is "
            "predicted by a model that did not train on it.\n"
            "- **Score cutoff (threshold):** the line above which a model "
            "score is called a blocker. Lowering it usually finds more "
            "blockers but also raises more false alarms."
        ),
        "feature_study_literature_title": "Published study (technical context)",
        "feature_study_literature": (
            "**Published reference (CardioTox net, Karim et al., 2021):** "
            "its best internal 10-fold CV ensemble reported ROC-AUC 0.930, "
            "precision (PPV) 0.871, recall (sensitivity) 0.864, and MCC "
            "0.720. Across three external sets, precision was 0.893, 0.455, "
            "and 0.113, while recall was 0.833, 0.909, and 0.794. Its split "
            "protocol differs from our scaffold CV, so these are context, "
            "not a direct comparison. This feature study targets at least "
            "90% pooled training OOF recall, then maximizes precision. "
            "[Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC8365955/)."
        ),
        "feature_study_winner": "Best setup in the training checks",
        "feature_study_test": "Check on the separate test set",
        "feature_test_comparison": "Separate test set: new setup vs. current setup",
        "feature_test_model": "Information given to the model",
        "feature_test_fp": "False positives",
        "feature_test_fn": "Missed inhibitors",
        "feature_baseline_name": "Current binary Morgan + six descriptors",
        "feature_study_test_caveat": (
            "Count Morgan was slightly ahead on this test set: 90.83% of "
            "blockers found versus 90.76% for the current setup, and 13 fewer "
            "false alarms. This test set was used in earlier experiments, so "
            "the difference is not proof that the new setup is better."
        ),
        "feature_study_missing": (
            "Feature-study results are not available. Run "
            "`python -m src.feature_study` to generate them."
        ),
        "feature_candidate": "Features",
        "feature_oof_precision": "Correct alerts (precision)",
        "feature_oof_recall": "Real blockers found (recall)",
        "feature_candidates_compared": "Setups compared",
        "feature_threshold": "Score cutoff",
        "feature_oof_missed": "Blockers missed in training checks",
        "feature_fold_recall": "Found in each check (recall range)",
        "feature_study_takeaway": (
            "In plain terms: {candidate} found {winner_recall:.2%} of known "
            "blockers in the training checks, and {winner_precision:.2%} of "
            "its alerts were correct. The current setup found "
            "{baseline_recall:.2%}, with {baseline_precision:.2%} of alerts "
            "correct. On the previously seen test set, {candidate} found "
            "{test_recall:.2%} and {test_precision:.2%} of its alerts were "
            "correct. This small difference needs a fresh test before we can "
            "call it a real improvement."
        ),
        "feature_candidates": {
            "Count Morgan + six descriptors": "Count Morgan + six descriptors",
            "Binary Morgan + six descriptors + three structural counts": (
                "Binary Morgan + six descriptors + 3 structural counts"
            ),
            "Binary Morgan + six descriptors": "Binary Morgan + six descriptors",
            "Without TPSA (A^2)": "Without TPSA",
            "Without Hydrogen-bond acceptors": "Without H-bond acceptors",
            "Without Rotatable bonds": "Without rotatable bonds",
            "Without Molecular weight (Da)": "Without molecular weight",
            "Without Hydrogen-bond donors": "Without H-bond donors",
            "Without cLogP": "Without cLogP",
            "Binary Morgan only": "Binary Morgan only",
            "Six descriptors only": "Six descriptors only",
        },
        "feature_chart_precision": "Correct alerts in training checks",
        "feature_study_sections": [
            {
                "title": "1. Start with Binary Morgan + 6 descriptors",
                "compare": (
                    "This is the starting setup: the Binary Morgan fingerprint "
                    "plus all six descriptors. Then we repeat the test six times, "
                    "removing one descriptor type each time (for example, cLogP), "
                    "while keeping Binary Morgan and the other five descriptors. "
                    "We remove that whole input for every molecule—not one "
                    "molecule's individual value."
                ),
                "finding": (
                    "At the same recall target, removing cLogP caused the "
                    "largest precision drop: 72.20% to 71.13%. Removing each "
                    "of the other five descriptors also lowered precision."
                ),
            },
            {
                "title": "2. Fingerprint, descriptors, or both?",
                "compare": (
                    "Compare the structure fingerprint alone, the six "
                    "calculated molecular properties alone, and both together."
                ),
                "finding": (
                    "At the recall target, the combination reached 72.20% "
                    "OOF precision, compared with 69.47% for fingerprint only "
                    "and 62.52% for descriptors only."
                ),
            },
            {
                "title": "3. Do three extra structure counts help?",
                "compare": (
                    "Compare the current setup with one that also counts "
                    "rings, aromatic rings, and nitrogen atoms."
                ),
                "finding": (
                    "Adding the three counts gave 71.89% OOF precision, "
                    "slightly below the 72.20% binary baseline."
                ),
            },
            {
                "title": "4. Binary Morgan vs. Count Morgan",
                "compare": (
                    "Both use Morgan fingerprints and the same six descriptors. "
                    "Binary Morgan records whether a pattern appears at least "
                    "once; Count Morgan also records how many times it appears."
                ),
                "finding": (
                    "Count Morgan reached 72.60% OOF precision at 90.03% "
                    "recall, versus 72.20% at 90.03% for binary Morgan. Its "
                    "previously inspected test result is descriptive."
                ),
            },
        ],
        "feature_chart_x": "OOF precision",
        "feature_chart_y": "Feature configuration",
        "feature_study_caveat": (
            "Important: 90% is the combined result across five training "
            "checks, not a promise for every check or future molecule. The "
            "separate test set has already been used during earlier work."
        ),
        "selected_metrics": "Selected-threshold test metrics",
        "default_metrics": "Default-rule test metrics",
        "selected_model": "Selected model: {model}",
        "cv_summary": "Scaffold CV AUPRC (mean +/- SD), folds: {folds}",
        "cv_model": "Model",
        "cv_auprc_mean": "AUPRC mean",
        "cv_auprc_std": "AUPRC SD",
        "test_summary": "Final test-set metrics",
        "threshold_summary": "Decision threshold: {threshold:.6f} (selected on training scaffold-CV)",
        "precision_policy": "Policy: training CV precision at least {target:.0%}, then maximum recall. The target is not guaranteed on new compounds.",
        "recall_policy": "Policy: maximum precision on training OOF while keeping recall at least {target:.0%}. This target is not guaranteed on new compounds.",
        "f1_policy": "Policy: maximum training CV F1.",
        "model_policy": "Model selected by maximum training OOF recall at precision ≥ {target:.0%}.",
        "recall_model_policy": "Model selected by maximum training OOF precision at recall ≥ {target:.0%}.",
        "candidate_recall": "OOF recall",
        "candidate_precision": "OOF precision",
        "candidate_threshold": "Threshold",
        "baseline_summary": "Original classifier decision rule (baseline)",
        "tuned_summary": "Test metrics at the selected threshold",
        "test_confusion": "Test-set classifications",
        "metric_labels": {
            "auprc": "AUPRC",
            "roc_auc": "ROC-AUC",
            "balanced_accuracy": "Balanced accuracy",
            "f1": "F1",
            "mcc": "MCC",
            "precision": "Precision",
            "recall": "Recall",
        },
        "confusion_labels": {
            "true_negatives": "True negatives",
            "false_positives": "False positives",
            "false_negatives": "False negatives",
            "true_positives": "True positives",
        },
        "model_missing": (
            "No trained model found. Add a labeled dataset and run the "
            "training command in the README to enable predictions."
        ),
        "dataset_missing": (
            "The local compound list is unavailable. You can still enter "
            "a SMILES string manually."
        ),
        "dataset_count": "{count:,} dataset compounds available.",
        "select_compound": "Compound SMILES",
        "select_placeholder": "Type to search compounds",
        "enter_new": "Enter new",
        "choose_existing": "Choose from dataset",
        "list_title": "All dataset compounds (sorted by SMILES)",
        "table_columns": {
            "compound_id": "Compound ID",
            "smiles": "SMILES",
            "label": "Reference label (1=blocker, 0=non-blocker)",
            "source_split": "Source split",
        },
        "smiles_label": "Compound SMILES",
        "placeholder": "For example: CCO",
        "submit": "Explore molecule",
        "invalid_smiles": "Enter a valid SMILES string.",
        "molecule": "Molecule",
        "properties": "Calculated properties",
        "properties_intro": (
            "These are estimates calculated from the molecular structure, not "
            "laboratory measurements. They describe general molecular "
            "characteristics and do not by themselves determine hERG activity."
        ),
        "property_label": "Property",
        "value_label": "Value",
        "meaning_label": "What it means",
        "prediction": "Prediction",
        "inhibitor": "Possible hERG inhibitor",
        "non_inhibitor": "Not predicted as a hERG inhibitor",
        "score": "Model score for inhibition",
        "descriptors": {
            "Molecular weight (Da)": "Molecular weight (Da)",
            "cLogP": "cLogP",
            "TPSA (A^2)": "TPSA (A^2)",
            "Hydrogen-bond donors": "Hydrogen-bond donors",
            "Hydrogen-bond acceptors": "Hydrogen-bond acceptors",
            "Rotatable bonds": "Rotatable bonds",
        },
        "descriptor_meanings": {
            "Molecular weight (Da)": (
                "The molecule's total mass, measured in daltons (Da)."
            ),
            "cLogP": (
                "An estimated preference for oily versus watery environments. "
                "Higher values usually mean the molecule is more oil-loving; "
                "this is not a direct solubility measurement."
            ),
            "TPSA (A^2)": (
                "Estimated surface area of the molecule's polar parts, in "
                "square angstroms. Higher values often go with lower passive "
                "passage through cell membranes, but this is not a rule."
            ),
            "Hydrogen-bond donors": (
                "Number of places that can donate a hydrogen in a hydrogen bond."
            ),
            "Hydrogen-bond acceptors": (
                "Number of places that can accept a hydrogen bond."
            ),
            "Rotatable bonds": (
                "Approximate count of bonds that can rotate; more can mean "
                "more molecular flexibility."
            ),
        },
    },
    "Հայերեն": {
        "title": "hERG-ի արգելակման կանխատեսում",
        "page_navigation": "Հավելվածի էջը",
        "evaluation_page": "Մոդելի գնահատում",
        "feature_page": "Հատկանիշների փորձ",
        "assessment_page": "Նախագծի մասին",
        "molecule_page": "Ընտրել մոլեկուլը",
        "workflow_cards": [
            ("⚗️", "1. Քիմիական միացության մուտքագրում", "SMILES տեքստային ձևաչափով"),
            (
                "⚛️",
                "2. Քիմիական կառուցվածքի վերլուծություն",
                "Molecular fingerprints և 6 descriptors",
            ),
            ("🧠", "3. Machine Learning մոդել", "Random Forest՝ 600 ծառով"),
        ],
        "workflow_threshold": "Որոշման շեմը՝ {threshold:.6f}",
        "workflow_outcomes": [
            ("✓", "Inhibitor", "Կանխատեսվում է որպես արգելակող", "positive"),
            ("⊖", "Non-inhibitor", "Կանխատեսվում է որպես չարգելակող", "negative"),
        ],
        "assessment_diagrams": {
            "dataset": {
                "kind": "stats",
                "items": [
                    ("13,445", "Միացություն", "Տվյալների ընդհանուր քանակը"),
                    ("6,727", "Չարգելակող", "Պիտակ՝ 0"),
                    ("6,718", "Արգելակող", "Պիտակ՝ 1"),
                ],
            },
            "evaluation": {
                "kind": "split",
                "total": ("13,445", "Տվյալաշարի բոլոր միացությունները"),
                "branches": [
                    ("10,765", "Մշակման մաս", "Մինչև 5 StratifiedGroupKFold փուլ"),
                    ("2,680", "Առանձին թեստ", "Վերջնական չափման համար"),
                ],
                "note": "Նույն Murcko scaffold-ով նման միացությունները մնում են նույն բաժնում։ Թեստը նախկին փորձերի ընթացքում դիտարկվել է։",
            },
            "threshold": {
                "kind": "flow",
                "items": [
                    ("Ուսուցման OOF scores", "Յուրաքանչյուր միացության score-ը ստացվել է այն մոդելից, որը չի սովորել այդ միացության վրա։"),
                    ("Ընտրել կանոնը", "Հասնել առնվազն 90% pooled recall-ի, ապա առավելագույնի հասցնել precision-ը։"),
                    ("Ամրագրել շեմը", "{threshold:.6f}․ ընտրվել է միայն ուսուցման OOF տվյալներով։"),
                    ("Գնահատել", "Ամրագրված կանոնը կիրառել առանձին test ընտրանքի վրա։"),
                ],
            },
            "results": {
                "kind": "stats",
                "items": [
                    ("73.82%", "Precision", "Արգելակիչ նշվածներից քանիսն էին ճիշտ"),
                    ("90.76%", "Recall", "Իրական արգելակիչներից քանիսը գտնվեցին"),
                    ("432", "Կեղծ ահազանգ", "Չարգելակիչ՝ սխալմամբ արգելակիչ նշված"),
                    ("124", "Բաց թողնված", "Իրական արգելակիչ՝ չարգելակիչ նշված"),
                ],
            },
            "features": {
                "kind": "bars",
                "note": "Հատկանիշների փորձը՝ OOF precision pooled recall ≥90%-ի դեպքում",
                "maximum": 80,
                "items": [
                    ("Միայն վեց descriptor", 62.52),
                    ("Միայն Morgan fingerprint", 69.47),
                    ("Morgan + վեց descriptor", 72.20),
                    ("Morgan + descriptor-ներ + երեք հաշվիչ", 71.89),
                    ("Count Morgan + վեց descriptor", 72.60),
                ],
            },
            "external_validation": {
                "kind": "stats",
                "items": [
                    ("285,545", "Scaffold-disjoint", "13,021 արգելակիչ · 4.56% տարածվածություն"),
                    ("8.95%", "Precision՝ ներկայիս շեմով", "Հետադարձ ստուգում · 95% միջակայք՝ 8.66%–9.26%"),
                    ("68.86%", "Recall՝ ներկայիս շեմով", "Հետադարձ ստուգում · 95% միջակայք՝ 67.73%–70.02%"),
                    ("0.7455", "ROC-AUC", "Average Precision՝ 0.1510"),
                    ("126 / 155", "Պիտակները համընկան", "29 նույն կառուցվածք տարբեր պիտակ ուներ"),
                ],
            },
            "external_diagnosis": {
                "kind": "table",
                "columns": ["Արտաքին assay արժեքի միջակայք", "Միացություններ", "Դիտված բաժին"],
                "items": [
                    ("≤ -80 (դրական)", "682", "74.63% գտնվել է"),
                    ("(-80, -60] (դրական)", "7,798", "70.98% գտնվել է"),
                    ("(-60, -50) (դրական)", "4,541", "64.35% գտնվել է"),
                    ("[-50, -40) (բացասական)", "6,299", "57.91% կեղծ դրական"),
                    ("[-40, 0) (բացասական)", "112,551", "40.07% կեղծ դրական"),
                    ("≥ 0 (բացասական)", "153,674", "27.62% կեղծ դրական"),
                ],
            },
            "glossary": {
                "kind": "glossary",
                "items": [
                    ("SMILES", "Մոլեկուլի կառուցվածքը տեքստով գրելու կարճ ձև։"),
                    ("Fingerprint", "Թվերի ցանկ, որը նշում է՝ մոլեկուլում կառուցվածքային փոքր մասեր կա՞ն։"),
                    ("Descriptor", "Մոլեկուլի որևէ հատկությունը նկարագրող թիվ, օրինակ՝ զանգվածը։"),
                    ("Scaffold", "Մոլեկուլի հիմնական կառուցվածքային կմախքը․ նման կմախք ունեցողները նույն խմբում են։"),
                    ("OOF score", "Ուսուցման միացության գնահատական, երբ այդ միացությունը դուրս է մնացել մոդելի ուսուցումից։"),
                    ("Threshold / շեմ", "Score-ի սահմանը, որով որոշվում է՝ արգելակիչ է, թե ոչ։"),
                    ("Precision", "Արգելակիչ նշվածներից իրականում արգելակիչների բաժինը։"),
                    ("Recall", "Բոլոր իրական արգելակիչներից մոդելի գտած բաժինը։"),
                    ("Ablation", "Հատկանիշը հանելուց հետո արդյունքը համեմատելն է․ սա կապ է ցույց տալիս, ոչ պատճառ։"),
                    ("Average Precision", "Մի թիվ, որը ցույց է տալիս՝ տարբեր շեմերի դեպքում մոդելը որքան լավ է վերևում դասավորում արգելակիչներին։"),
                    ("ROC-AUC", "Տարբեր շեմերի դեպքում որքան հաճախ է արգելակիչի score-ը բարձր ոչ արգելակիչի score-ից։"),
                    ("F1-score", "Մեկ թիվ, որը համադրում է precision-ն ու recall-ը։"),
                    ("MCC", "Ճիշտ և սխալ կանխատեսումների հավասարակշռված ամփոփ գնահատական՝ -1-ից 1։"),
                    ("Balanced accuracy", "Երկու դասերի ճիշտ ճանաչման բաժինների միջինը։"),
                ],
            },
        },
        "structure_explorer": {
            "title": "Ուսումնասիրենք մոլեկուլի կառուցվածքը",
            "intro": (
                "Սա ամինոֆենոլի օրինակ է՝ միայն բացատրության համար, ոչ "
                "տվյալաշարի միացություն կամ մոդելի կանխատեսում։ Ընտրեք "
                "ատոմն ու շառավիղը՝ Morgan-ի դիտարկած մոտակա հատվածը տեսնելու համար։"
            ),
            "groups_note": (
                "Այս օրինակում N-ը ազոտն է ամինո խմբում (–NH₂), O-ն՝ "
                "թթվածինը հիդրօքսիլ խմբում (–OH), իսկ վեցանկյունը՝ "
                "ածխածնի արոմատիկ օղակը։ Ջրածինները նկարում բացահայտ չեն երևում։"
            ),
            "atom_select": "Ո՞ր ատոմի համարն ուսումնասիրել",
            "radius_select": "Morgan-ի շառավիղը",
            "atom_names": {"N": "N — ազոտ", "O": "O — թթվածին", "C": "C — ածխածին"},
            "selected_atom_note": "Ընտրված է՝ {index} — {atom}",
            "radius_names": {
                0: "0 — միայն ատոմը",
                1: "1 — մեկ կապով հարևանները",
                2: "2 — մինչև երկու կապ հեռու",
            },
            "environment_caption": (
                "Նարնջագույնը ընտրված կենտրոնական ատոմն է, կապույտը՝ "
                "{radius} շառավղի մեջ ներառված հարևանները։ Կառուցվածքի "
                "մոտ երևում են նաև ատոմների համարները։"
            ),
            "bit_summary": (
                "Համապատասխան Morgan-ի hashed bit(եր)՝ **{bits}** · Binary "
                "Morgan-ը նշում է՝ bit-ը կա՞ (1), Count Morgan-ը պահում է "
                "ընտրված bit-ի hashed հանդիպումների թիվը ({count})։"
            ),
            "hash_note": (
                "Մոդելի fingerprint-ն ունի 2,048 դիրք։ Hash-ի պատճառով "
                "տարբեր կառուցվածքային մասեր երբեմն կարող են ընկնել նույն "
                "դիրքում, ուստի Count Morgan-ի թիվը միշտ չէ, որ մեկ քիմիական "
                "խմբի ճշգրիտ քանակն է։"
            ),
            "interpretation_note": (
                "Գունավորումը միայն կոդավորման օրինակն է․ չի նշանակում, որ "
                "այդ ատոմներն են առաջացնում hERG-ի արգելակումը կամ որոշել "
                "մոդելի կանխատեսումը։"
            ),
            "descriptor_title": "Ամբողջ մոլեկուլը նկարագրող վեց descriptor",
            "descriptor_intro": (
                "Այս արժեքները վերաբերում են ամբողջ օրինակ մոլեկուլին, ոչ "
                "միայն գունավորված հատվածին։ Դրանք հաշվարկված գնահատականներ "
                "են, ոչ լաբորատոր չափումներ։"
            ),
        },
        "assessment_content": """## 1. Ի՞նչ է իմ նախագիծը

**hERG Inhibition Prediction**-ը մեքենայական ուսուցման նախագիծ է, որը SMILES կառուցվածքից գնահատում է՝ արդյոք քիմիական միացությունը կարող է արգելակել hERG իոնային ալիքը։ hERG ալիքը մասնակցում է սրտի բջիջների էլեկտրական ազդակների կարգավորմանը։ Դրա արգելակումը կարող է կապված լինել սրտի ռիթմի խանգարման վտանգի հետ, այդ պատճառով այն կարևոր է դեղերի անվտանգության հետազոտություններում։

Հավելվածում մուտքագրում ենք մոլեկուլի SMILES-ը, հաշվարկում դրա կառուցվածքային հատկանիշները, ապա մոդելը տալիս է **արգելակիչ / չարգելակիչ** դասակարգում և score։ Սա նախնական հետազոտական կանխատեսում է, ոչ լաբորատոր չափում կամ բժշկական եզրակացություն։

## 2. Ինչպե՞ս է աշխատում նախագիծը

<!-- workflow_diagram -->

**2-րդ քայլը՝ պարզ ասած․** RDKit-ը SMILES-ից ստանում է մոլեկուլի կառուցվածքը, ապա հաշվում է Morgan fingerprint-ն ու վեց descriptor-ները։ Այս թվային հատկանիշներն են փոխանցվում մոդելին։

<!-- molecule_concepts -->

## 3. Տվյալները՝ dataset

Օգտագործել եմ Karim et al.-ի hERG տվյալաշարը՝ [հրապարակված տվյալաշար](https://huggingface.co/datasets/jablonkagroup/herg_karim_et_al)։ Յուրաքանչյուր տող ներառում է `compound_id`, `smiles`, `label` (0 կամ 1) և սկզբնական բաժանման մասին `source_split` տեղեկությունը։ Դասերը գրեթե հավասարակշռված են։

<!-- assessment:dataset -->

Մինչ մոդելավորումը ստուգել եմ բացակայող արժեքները, սխալ կամ դատարկ SMILES-ները, կրկնվող կառուցվածքները և պիտակների հակասությունները։ Այս ստուգումներում խնդիրներ չեն հայտնաբերվել։ Canonical SMILES-ի համեմատությունը, սակայն, աղերի, պրոտոնացման և տաուտոմերների ամբողջական ստանդարտացում չէ։

## 4. Ինչպե՞ս եմ թվայնացրել քիմիական կառուցվածքը

Մոդելի համար SMILES-ը վերածվում է 2 տեսակի թվային հատկանիշների։

### Morgan fingerprint

Մոլեկուլի տեղային կառուցվածքային ենթամասերը կոդավորվում են թվային վեկտորում։ Գործող մոդելում օգտագործվում է **radius 2, 2048 bit** fingerprint։ Պարզեցված ասած՝ բիթը ցույց է տալիս, թե համապատասխան կառուցվածքային նշանը մոլեկուլում կա՞։

### Վեց molecular descriptor

| Հատկանիշ | Ինչ է նկարագրում |
|---|---|
| Molecular Weight | Մոլեկուլի զանգվածը |
| cLogP | Լիպոֆիլության հաշվարկային գնահատականը |
| TPSA | Բևեռային մակերեսը |
| H-bond Donors | Ջրածնային կապի դոնորների քանակը |
| H-bond Acceptors | Ջրածնային կապի ընդունիչների քանակը |
| Rotatable Bonds | Պտտվող կապերի քանակը |

Այսպիսով՝ գործող մոդելի մուտքը **2054 հատկանիշ** է՝ 2048 fingerprint bit և 6 descriptor։ Սրանք կառուցվածքի նկարագրիչներ են, ոչ թե կենսաբանական պատճառների ապացույց։

## 5. Ինչպե՞ս եմ ընտրել մոդելը

Փորձարկել եմ Random Forest, Extra Trees և Support Vector Machine (SVM) տարբերակներ ու տարբեր հատկանիշային ներկայացումներ։ Ընթացիկ demo-ի մոդելը **Random Forest է՝ 600 ծառով և class-balanced կարգավորմամբ**։ Այն ընտրվել է փորձարկված տարբերակների արդյունքների հիման վրա, ոչ այն պատճառով, որ ցանկացած խնդրում Random Forest-ը լավագույնն է։

Պարզեցված համեմատություն՝ պատկերացրու 600 որոշման ծառ, որոնցից յուրաքանչյուրը գնահատում է միացությունը, իսկ վերջում դրանց ձայները միավորվում են։ Դրանք ծառեր են, ոչ թե անկախ փորձագետներ։

## 6. Ինչպե՞ս եմ գնահատել մոդելը

Տվյալները բաժանել եմ ըստ քիմիական scaffold-ների, ոչ թե սովորական պատահական տողերով։ Նույն Murcko scaffold-ով միացությունները պահվում են նույն բաժնում, որպեսզի շատ նման կառուցվածքները չհայտնվեն և՛ ուսուցման, և՛ վերջնական թեստի մեջ։

<!-- assessment:evaluation -->

Յուրաքանչյուր development միացության OOF score-ը ստացվում է այն fold-ի մոդելից, որը չի սովորել այդ միացության կամ նույն խմբի վրա։ Վերջնական test-ը պահվել է threshold-ի և մոդելի ընտրությունից դուրս։ Այնուամենայնիվ, test ընտրանքը նախագծի ընթացքում բազմիցս դիտարկվել է, հետևաբար վերջին համեմատությունները նոր անկախ վավերացում չեն։

## 7. Threshold-ի ընտրություն

Threshold-ը որոշում է՝ score-ի որ արժեքից սկսած միացությունը դասակարգել inhibitor։ Ընթացիկ նպատակը **ուսուցման pooled OOF տվյալներում հասնել առնվազն 90% recall-ի և այդ պայմանով առավելագույնի հասցնել precision-ը**։ Ընտրված շեմով ուսուցման OOF precision-ը **72.20%** էր, recall-ը՝ **90.03%**։ Threshold-ը ընտրվում է միայն ուսուցման OOF score-ներով։

<!-- assessment:threshold -->

90%-ը համընդհանուր գիտական շեմ չէ․ դա այս նախագծի recall-first աշխատանքային որոշումն է։ Ավելի շատ իրական inhibitor գտնելը սովորաբար նշանակում է նաև ավելի շատ կեղծ դրական կանխատեսումներ։ 90% pooled OOF նպատակը չի երաշխավորում նույն recall-ը յուրաքանչյուր fold-ում կամ ապագա միացությունների համար։

## 8. Վերջնական արդյունքները

Ներկայում ընտրված շեմով 2,680 միացության held-out scaffold test-ի արդյունքներն են՝

<!-- assessment:results -->

Ընտրված շեմով մոդելը գտել է իրական inhibitor-ների **90.76%**-ը, իսկ inhibitor նշվածների մեջ ճիշտ է եղել **73.82%**-ը։ **124 false negative**-ը իրական inhibitor-ներ են, որոնք բաց են թողնվել։ Precision-ը ընդհանուր ճշտություն չէ․ այն ճիշտ դրականների բաժինն է մոդելի դրական կանխատեսումների մեջ։

Մյուս test չափանիշները՝ **Average Precision 0.9015**, **ROC-AUC 0.8957**, **F1-score 0.8142**, **MCC 0.6010**, **balanced accuracy 0.7924**։

## 9. Ի՞նչ փորձեր եմ արել հատկանիշների ազդեցությունը հասկանալու համար

Հատկանիշների ընթացիկ փորձի շեմն ընտրվել է՝ pooled training OOF recall ≥90% ապահովելուց հետո precision-ն առավելագույնի հասցնելու համար։ Count Morgan-ը OOF-ում առաջինն էր՝ **72.60% precision և 90.03% recall**, binary baseline-ի **72.20% և 90.03%** ցուցանիշների համեմատ։ cLogP-ը հանելիս precision-ն ամենաշատը նվազեց՝ 72.20%-ից 71.13%։

<!-- assessment:features -->

Նախկինում դիտարկված held-out test-ում Count Morgan-ը ստացավ **74.42% precision և 90.83% recall** (419 կեղծ դրական, 123 բաց թողնված), իսկ binary baseline-ը՝ **73.82% և 90.76%** (432 / 124)։ Տարբերությունը փոքր է և նկարագրական․ սա անկախ հաստատում չէ կամ ապացույց, որ աճը մեծ է աղմուկից։ Count Morgan-ը նոր արտաքին վավերացման թեկնածու է, ոչ հաստատված բարելավում։

## 10. Նախագծի շուրջ կառուցված աշխատանքը

- **14 Jupyter notebook**՝ տվյալների ուսումնասիրության, մոդելների ու հատկանիշների համեմատության, threshold-ի և սխալների վերլուծության համար։
- **Streamlit հավելված**՝ երեք լեզվով ինտերֆեյսով․ կարելի է մուտքագրել SMILES, տեսնել կառուցվածքը, հաշվարկված հատկությունները և կանխատեսումը։
- **57 ավտոմատացված թեստ**՝ տվյալների մշակման, մոդելավորման, պահպանման և հավելվածի գործառույթների համար։

## 11. Արտաքին ստուգում՝ TDC hERG Central տվյալաշարով

Մոդելը հետադարձորեն գնահատվել է hERG Central-ի assay տվյալներով՝ **306,893** սկզբնական գրառում։ Տվյալների աղբյուրում դրական պիտակը նշանակում է `hERG_at_10uM < -50`։ Ստուգվել են սխալ կառուցվածքներն ու հակասող պիտակները, հեռացվել են **14 կրկնվող կառուցվածք** և **155 ճշգրիտ կառուցվածք**, որոնք առկա էին նաև Karim-ի ուսուցման տվյալներում։ Ստորև հիմնական արդյունքը ավելի խիստ ընտրանքի համար է, որտեղ ուսուցման հետ ընդհանուր Murcko scaffold չկա։ Ներկայիս **0.363303** շեմով այս նախկինում ուսումնասիրված արտաքին տվյալաշարում precision-ը **8.95%** է, recall-ը՝ **68.86%**։ Սա հետադարձ հաշվարկ է արդեն դիտարկված տվյալների վրա, ոչ անկախ հաստատում։

<!-- assessment:external_validation -->

Ներկայիս շեմով scaffold-disjoint ընտրանքում մոդելը գտել է **8,966** արգելակիչ, տվել **91,202 կեղծ ահազանգ** և բաց է թողել **4,055** արգելակիչ։ Precision-ը **8.95%** է (scaffold bootstrap-ի 95% միջակայք՝ **8.66%–9.26%**), recall-ը՝ **68.86%** (**67.73%–70.02%**)։ Average Precision-ը (**0.1510**) բարձր է դրական դասի 4.56% տարածվածությունից, իսկ ROC-AUC-ը **0.7455** է․ այս երկու դասավորման չափանիշները շեմից կախված չեն։ Նախկին **0.642487** շեմով նույն ընտրանքում precision-ը **25.62%** էր, recall-ը՝ **13.19%**․ կեղծ ահազանգերն ավելի քիչ էին, բայց շատ ավելի շատ inhibitor-ներ էին բաց թողնվում։

Ուսուցման տվյալներում դասերը գրեթե հավասարակշռված էին՝ **49.97% արգելակիչ**, իսկ արտաքին ընտրանքում դրական պիտակ ուներ միայն **4.56%**-ը։ Դրականների այս անհավասարակշռությունը կարող է զգալիորեն նվազեցնել precision-ը։ Արտաքին տվյալաշարը նախկինում ուսումնասիրվել է, հետևաբար նոր շեմի այս արդյունքները հետադարձ ախտորոշիչ են։

Երկու սկզբնական տվյալաշարերում հանդիպող **155 նույնական կառուցվածքներից** պիտակները համընկել են **126-ում (81.29%)**, իսկ **29-ում տարբեր են եղել**։ Այս միացությունները արտաքին գնահատումից բացառվել են։ Տարբերությունը ցույց է տալիս, որ երկու տվյալաշարերի պիտակները լիովին փոխարինելի չեն, բայց այս փոքր համընկնումը չի բացատրում բոլոր սխալները և չի հաստատում պիտակների տարբերության պատճառը։

Ներկայիս շեմով մոդելը գտել է `≤ -80` assay արժեք ունեցող դրականների **74.63%**-ը, `(-80, -60]` խմբի **70.98%**-ը և `(-60, -50)` խմբի **64.35%**-ը։ Բացասականների կեղծ դրականների բաժինը եղել է **57.91%**՝ `[-50, -40)`-ում, **40.07%**՝ `[-40, 0)`-ում, և **27.62%**՝ `≥ 0`-ում։ Սա ցույց է տալիս բարձր recall-ի փոխզիջումը՝ ավելի շատ կեղծ դրականներ։

<!-- assessment:external_diagnosis -->

Համեմատության համար՝ ճշգրիտ կառուցվածքով նոր ընտրանքը (որտեղ scaffold-ները կարող են համընկնել) ներառել է **306,724** միացություն․ ներկայիս շեմով precision՝ **8.98%**, recall՝ **68.72%**, Average Precision՝ **0.1526**, ROC-AUC՝ **0.7505**։ TDC-ն տվյալաշարի լիցենզիան նշում է որպես չճշտված, ուստի այն նախագծի հետ չի տարածվում։ Սա հետահայաց benchmark է, ոչ կլինիկական կամ լաբորատոր աշխատանքի հաստատում։

## Տերմինները՝ պարզ լեզվով

<!-- assessment:glossary -->

**Ամփոփում․** նախագիծը կառուցվածքային տվյալներից hERG-ի հնարավոր արգելակիչներ գտնելու գործիք է՝ training OOF-ում recall ≥90% և այդ պայմանով առավելագույն precision նպատակով։ cLogP-ի ազդեցությունը չափվել է պատմական հատկանիշների փորձերում։ Ներկայիս շեմի հետադարձ արտաքին ստուգման ժամանակ recall-ն աճել է, բայց precision-ը կտրուկ նվազել է․ տվյալաշարը նախկինում ուսումնասիրվել է, ուստի սա անկախ հաստատում չէ։ Հաջորդը պետք է ուսումնասիրել assay-ների տարբերությունները և ստուգել լրացուցիչ անկախ տվյալներով։""",
        "intro": (
            "Ուսումնասիրեք մոլեկուլը՝ օգտագործելով դրա SMILES տողը, և "
            "մոդելի ուսուցումից հետո ստացեք hERG-ի արգելակման կանխատեսում։"
        ),
        "notice": (
            "Այս ուսումնական մոդելը չի փոխարինում փորձարարական "
            "վավերացմանը կամ բժշկական գնահատմանը։"
        ),
        "model_ready": "hERG-ի ուսուցանված մոդելը պատրաստ է։",
        "evaluation_title": "Մոդելի գնահատում (առանձին պահված scaffold թեստային ընտրանք)",
        "evaluation_intro": (
            "Մոդելը ստուգվում է այն միացությունների վրա, որոնք չեն "
            "օգտագործվել մոդելն ընտրելու համար։ Նման մոլեկուլային scaffold "
            "ունեցող միացությունները մնում են նույն բաժնում։"
        ),
        "split_summary": (
            "Մշակման տվյալներ՝ {train_size:,} միացություն · Վերջնական "
            "թեստ՝ {test_size:,} միացություն · Միայն ուսուցման տվյալներով "
            "խաչաձև ստուգում՝ {folds} փուլ"
        ),
        "results_title": "Վերջնական թեստի արդյունքները՝ ընտրված շեմով",
        "ap_help": (
            "Average Precision-ը ցույց է տալիս՝ որքան լավ է մոդելը "
            "արգելակիչներին բարձր դասում չարգելակիչներից՝ տարբեր շեմերի "
            "դեպքում։ Բարձր արժեքն ավելի լավ է։"
        ),
        "roc_help": (
            "ROC-AUC-ը չափում է՝ տարբեր շեմերի դեպքում որքան լավ է մոդելը "
            "արգելակիչը բարձր դասում չարգելակիչից։ 0.5-ը պատահական մակարդակն "
            "է, 1.0-ը՝ իդեալականը։"
        ),
        "precision_help": (
            "Թեստային տվյալներում մոդելի կողմից որպես արգելակիչ նշված "
            "միացություններից քանիսն էին իրականում արգելակիչ։"
        ),
        "recall_help": (
            "Թեստային տվյալներում բոլոր իրական արգելակիչներից քանիսը "
            "հայտնաբերեց մոդելը։"
        ),
        "confusion_title": "Թեստային տվյալների դասակարգման արդյունքը",
        "confusion_intro": (
            "Ստորև համեմատվում են դասակարգչի սկզբնական կանոնն ու ընտրված "
            "շեմը։ Կեղծ բացասականը արգելակիչ է, որը մոդելը բաց է թողել։"
        ),
        "default_rule": "Սկզբնական կանոն",
        "selected_rule": "Ընտրված շեմ",
        "presenter_notes": "Ներկայացման հուշումներ",
        "presenter_script": (
            "Կարող եք ասել․ «Վերջնական ստուգման համար առանձին պահել ենք "
            "{test_size:,} միացություն՝ բաժանված ըստ մոլեկուլային scaffold-ի։ "
            "Շեմն ընտրել ենք միայն ուսուցման տվյալներով։ Առանձին թեստի "
            "արդյունքում մոդելի կողմից արգելակիչ նշված միացությունների "
            "{precision:.1%}-ն իրականում արգելակիչ էր, իսկ բոլոր իրական "
            "արգելակիչներից հայտնաբերեցինք {recall:.1%}-ը։ Այս շեմով մոդելը "
            "բաց է թողել {false_negatives:,} արգելակիչ»։"
        ),
        "presenter_caveat": (
            "Կարևոր․ ցուցադրված թեստային արդյունքները ստացվել են առանձին "
            "պահված ընտրանքի վրա։ Ինտերակտիվ ցուցադրման համար պահպանված "
            "մոդելն այնուհետև վերաուսուցանվում է ամբողջ տվյալաշարի վրա։ "
            "Հետևաբար ցանկի միացությունների կանխատեսումները անկախ թեստային "
            "արդյունքներ չեն։ Մոդելի գնահատականը լաբորատոր չափում կամ "
            "կլինիկական եզրակացություն չէ։"
        ),
        "technical_details": "Տեխնիկական մանրամասներ և մոդելների համեմատություն",
        "feature_study_title": "Ի՞նչ տեղեկությունն է օգնում գտնել hERG արգելակող նյութերը",
        "feature_study_intro": (
            "Համեմատել ենք մոլեկուլը մոդելին նկարագրելու 11 տարբերակ։ "
            "Նպատակն է ուսուցման ստուգումների ընթացքում գտնել հայտնի "
            "արգելակիչների առնվազն 100-ից 90-ը, ապա հնարավորինս քիչ սխալ "
            "ահազանգ տալ։ Մոդելը չի փոխվել․ բոլոր տարբերակները փորձարկվել են "
            "600 ծառով Random Forest-ով։"
        ),
        "feature_study_note": (
            "90% նպատակը հաշվվել է ուսուցման բոլոր հինգ ստուգումները միասին․ "
            "առանձին ստուգման արդյունքը կարող է 90%-ից ցածր լինել։ Առանձին "
            "թեստային տվյալներն արդեն դիտարկվել են նախորդ փորձերում, ուստի "
            "արդյունքը տեղեկատու է, բայց անկախ հաստատում չէ։"
        ),
        "feature_study_terms_title": "Տերմինները՝ պարզ լեզվով",
        "feature_study_glossary": (
            "- **Հատկանիշ**․ մոլեկուլի մասին տեղեկություն, որն օգտագործում է "
            "մոդելը կանխատեսում անելիս։\n"
            "- **Fingerprint (մոլեկուլի կառուցվածքի թվային նկարագրություն)**․ "
            "պատկերացրու մոլեկուլի փոքր կառուցվածքային մասերի ստուգաթերթ։ "
            "Morgan եղանակը նայում է յուրաքանչյուր ատոմին ու նրա մոտակա "
            "ատոմներին, դրանցից ստանում է փոքր մասերի ցանկ և այն վերածում "
            "թվերի։\n"
            "- **Binary Morgan**․ «կա՞, թե՞ չկա» ստուգաթերթ է։ Եթե մի "
            "կառուցվածքային մաս կա գոնե մեկ անգամ՝ նշվում է 1, եթե չկա՝ 0։ "
            "Նույն մասի կրկնվելը 1-ը չի փոխում։\n"
            "- **Count Morgan**․ նույն տեսակի մասերի համար հաշվում է նաև "
            "կրկնությունների քանակը։ Օրինակ՝ եթե մի մասը հանդիպում է 3 "
            "անգամ, գրանցվում է 3, ոչ թե պարզապես 1։\n"
            "- **Մոլեկուլի 6 հաշվարկված հատկություն (descriptor)**․ "
            "մոլեկուլի զանգվածը, cLogP-ը (յուղային կամ ջրային միջավայրի "
            "նկատմամբ նախընտրությունը), TPSA-ն (բևեռային մակերեսը), "
            "ջրածնային կապ տվող և ընդունող տեղերի քանակը, ինչպես նաև "
            "պտտվող կապերի քանակը։\n"
            "- **Recall՝ գտնված իրական արգելակիչների բաժին**․ իրական "
            "արգելակիչներից քանիսն է մոդելը գտել։ Նպատակն է՝ ուսուցման "
            "ստուգումների միասնական արդյունքով գտնել առնվազն 90%-ը։\n"
            "- **Precision՝ ճիշտ ահազանգերի բաժին**․ որպես արգելակիչ նշված "
            "նյութերից քանիսն են իսկապես արգելակիչ։ Բարձր ցուցանիշը նշանակում "
            "է՝ ավելի քիչ սխալ ահազանգ։\n"
            "- **OOF ստուգում**․ ուսուցման տվյալների փորձնական ստուգում․ "
            "յուրաքանչյուր նյութ կանխատեսվում է այնպիսի մոդելով, որը չի "
            "ուսուցանվել այդ նյութի վրա։\n"
            "- **Շեմ**․ մոդելի գնահատականի այն սահմանը, որից վեր նյութը "
            "համարվում է հնարավոր արգելակիչ։ Շեմն իջեցնելը սովորաբար օգնում "
            "է գտնել ավելի շատ արգելակիչ, բայց ավելացնում է սխալ ահազանգերը։"
        ),
        "feature_study_literature_title": "Հրապարակված հետազոտություն (մասնագիտական համատեքստ)",
        "feature_study_literature": (
            "**Հրապարակված հենանիշ (CardioTox net, Karim et al., 2021).** "
            "Հեղինակների լավագույն ներքին՝ 10-փուլ CV համակցված մոդելը "
            "ստացել է ROC-AUC 0.930, precision (PPV) 0.871, recall "
            "(sensitivity) 0.864 և MCC 0.720։ Երեք անկախ արտաքին ընտրանքներում "
            "precision-ը եղել է 0.893, 0.455 և 0.113, իսկ recall-ը՝ 0.833, "
            "0.909 և 0.794։ Նրանց բաժանման եղանակը տարբերվում է մեր scaffold "
            "CV-ից, ուստի թվերը համատեքստային հենանիշներ են, ոչ թե ուղղակի "
            "համեմատություն։ Այս փորձի նպատակը ուսուցման OOF տվյալներում "
            "առնվազն 90% recall է, ապա այդ պայմանով առավելագույն precision-ը։ "
            "[Հոդվածը](https://pmc.ncbi.nlm.nih.gov/articles/PMC8365955/)։"
        ),
        "feature_study_winner": "Լավագույն տարբերակը՝ ուսուցման ստուգումներում",
        "feature_study_test": "Ստուգում՝ առանձին պահված տվյալների վրա",
        "feature_test_comparison": "Առանձին test տվյալներ․ նոր ու գործող տարբերակներ",
        "feature_test_model": "Մոդելին տրված տեղեկությունը",
        "feature_test_fp": "Կեղծ դրականներ",
        "feature_test_fn": "Բաց թողած արգելակիչներ",
        "feature_baseline_name": "Գործող binary Morgan + 6 descriptor",
        "feature_study_test_caveat": (
            "Count Morgan-ը այս test-ում փոքր-ինչ առաջ էր․ գտավ արգելակիչների "
            "90.83%-ը՝ գործող տարբերակի 90.76%-ի դիմաց, և տվեց 13-ով պակաս "
            "սխալ ահազանգ։ Բայց այս test-ն արդեն օգտագործվել է նախորդ "
            "փորձերում, ուստի տարբերությունը դեռ չի ապացուցում, որ նոր "
            "տարբերակն իսկապես ավելի լավն է։"
        ),
        "feature_study_missing": (
            "Հատկանիշների փորձի արդյունքները հասանելի չեն։ Գործարկեք "
            "`python -m src.feature_study` հրամանը՝ դրանք ստանալու համար։"
        ),
        "feature_candidate": "Հատկանիշներ",
        "feature_oof_precision": "Ճիշտ ահազանգերի բաժին (precision)",
        "feature_oof_recall": "Գտնված իրական արգելակիչների բաժին (recall)",
        "feature_candidates_compared": "Համեմատված տարբերակներ",
        "feature_threshold": "Գնահատականի շեմ",
        "feature_oof_missed": "Ուսուցման ստուգումներում բաց թողնվածներ",
        "feature_fold_recall": "Գտնվածների բաժինը՝ ըստ ստուգման",
        "feature_study_takeaway": (
            "Պարզ ասած՝ «{candidate}» տարբերակը ուսուցման ստուգումներում գտավ հայտնի "
            "արգելակիչների {winner_recall:.2%}-ը, իսկ դրա ահազանգերի "
            "{winner_precision:.2%}-ը ճիշտ էր։ Գործող տարբերակը գտավ "
            "{baseline_recall:.2%}-ը, իսկ դրա ահազանգերի "
            "{baseline_precision:.2%}-ը ճիշտ էր։ Նախկինում դիտարկված test-ում "
            "«{candidate}»-ը գտավ {test_recall:.2%}-ը, և ահազանգերի "
            "{test_precision:.2%}-ը ճիշտ էր։ Այս փոքր տարբերակը հաստատելու "
            "համար պետք է նոր, անկախ test տվյալներ։"
        ),
        "feature_candidates": {
            "Count Morgan + six descriptors": "Count Morgan + 6 descriptor",
            "Binary Morgan + six descriptors + three structural counts": (
                "Binary Morgan + 6 descriptor + 3 կառուցվածքային հաշվիչ"
            ),
            "Binary Morgan + six descriptors": "Binary Morgan + 6 descriptor",
            "Without TPSA (A^2)": "Առանց TPSA-ի",
            "Without Hydrogen-bond acceptors": "Առանց ջրածնային կապի ընդունիչների",
            "Without Rotatable bonds": "Առանց պտտվող կապերի",
            "Without Molecular weight (Da)": "Առանց մոլեկուլային զանգվածի",
            "Without Hydrogen-bond donors": "Առանց ջրածնային կապի դոնորների",
            "Without cLogP": "Առանց cLogP-ի",
            "Binary Morgan only": "Միայն binary Morgan",
            "Six descriptors only": "Միայն վեց descriptor",
        },
        "feature_chart_precision": "Ճիշտ ահազանգերի բաժին՝ ուսուցման ստուգումներում",
        "feature_study_sections": [
            {
                "title": "1. Սկսում ենք Binary Morgan + 6 descriptor տարբերակից",
                "compare": (
                    "Սա ելակետային տարբերակն է՝ Binary Morgan fingerprint-ը "
                    "և բոլոր 6 descriptor-ները միասին։ Հետո վեց անգամ կրկնում "
                    "ենք փորձը՝ ամեն անգամ հանելով descriptor-ի մեկ տեսակ "
                    "(օրինակ՝ cLogP-ը), բայց թողնելով fingerprint-ն ու մյուս "
                    "5 descriptor-ը։ Հեռացնում ենք այդ ամբողջ մուտքային "
                    "սյունակը բոլոր մոլեկուլների համար, ոչ թե մեկ մոլեկուլի "
                    "մեկ արժեքը։"
                ),
                "finding": (
                    "Նույն recall-ի նպատակի դեպքում cLogP-ը հանելիս precision-ն "
                    "ամենաշատը նվազեց՝ 72.20%-ից 71.13%։ Մյուս հինգ descriptor-"
                    "ներից յուրաքանչյուրը հանելիս նույնպես precision-ն ընկավ։"
                ),
            },
            {
                "title": "2. Fingerprint, descriptor-ներ, թե՞ երկուսը միասին",
                "compare": (
                    "Համեմատում ենք միայն կառուցվածքային fingerprint-ը, "
                    "միայն մոլեկուլի 6 հաշվարկված հատկությունները և երկուսը "
                    "միասին։"
                ),
                "finding": (
                    "Recall-ի նույն նպատակի դեպքում համադրության OOF precision-ը "
                    "72.20% էր, միայն fingerprint-ինը՝ 69.47%, իսկ միայն "
                    "descriptor-ներինը՝ 62.52%։"
                ),
            },
            {
                "title": "3. Օգնո՞ւմ են կառուցվածքի երեք լրացուցիչ հաշվարկները",
                "compare": (
                    "Համեմատում ենք գործող տարբերակը օղակների, արոմատիկ "
                    "օղակների և ազոտի ատոմների քանակը հաշվող լրացուցիչ "
                    "տեղեկություններով տարբերակի հետ։"
                ),
                "finding": (
                    "Երեք հաշվիչ ավելացնելիս OOF precision-ը դարձավ 71.89%՝ "
                    "binary baseline-ի 72.20%-ի փոխարեն։"
                ),
            },
            {
                "title": "4. Binary Morgan-ի և Count Morgan-ի համեմատությունը",
                "compare": (
                    "Երկուսն էլ օգտագործում են Morgan fingerprint և նույն "
                    "6 descriptor-ը։ Binary Morgan-ը նշում է՝ կառուցվածքային "
                    "մասն առկա՞ է գոնե մեկ անգամ, իսկ Count Morgan-ը նաև "
                    "հաշվում է դրա հանդիպումների քանակը։"
                ),
                "finding": (
                    "Count Morgan-ը հասավ 72.60% OOF precision-ի և 90.03% "
                    "recall-ի, իսկ binary Morgan-ը՝ 72.20% precision-ի և "
                    "նույն 90.03% recall-ի։ Test-ի արդյունքը նկարագրական է։"
                ),
            },
        ],
        "feature_chart_x": "OOF precision",
        "feature_chart_y": "Հատկանիշների կազմ",
        "feature_study_caveat": (
            "Կարևոր է․ 90%-ը հինգ ուսուցման ստուգումների միասնական արդյունքն "
            "է, ոչ թե յուրաքանչյուր ստուգման կամ ապագա մոլեկուլի երաշխիք։ "
            "Առանձին test տվյալներն արդեն օգտագործվել են նախկին աշխատանքում։"
        ),
        "selected_metrics": "Թեստի չափանիշները՝ ընտրված շեմով",
        "default_metrics": "Թեստի չափանիշները՝ սկզբնական կանոնով",
        "selected_model": "Ընտրված մոդելը՝ {model}",
        "cv_summary": "Scaffold CV AUPRC (միջին +/- ստանդարտ շեղում), փուլեր՝ {folds}",
        "cv_model": "Մոդել",
        "cv_auprc_mean": "AUPRC միջին",
        "cv_auprc_std": "AUPRC ստանդարտ շեղում",
        "test_summary": "Վերջնական թեստային ընտրանքի չափանիշներ",
        "threshold_summary": "Որոշման շեմ՝ {threshold:.6f} (ընտրվել է ուսուցման scaffold-CV-ի հիման վրա)",
        "precision_policy": "Կանոն․ ուսուցման CV-ի precision-ը առնվազն {target:.0%}, ապա առավելագույն recall։ Այս նպատակը երաշխավորված չէ նոր միացությունների համար։",
        "recall_policy": "Կանոն․ ուսուցման OOF-ում recall-ը պահել առնվազն {target:.0%}, այդ պայմանով առավելագույնի հասցնելով precision-ը։ Նպատակը երաշխավորված չէ նոր միացությունների համար։",
        "f1_policy": "Կանոն․ ուսուցման CV-ի առավելագույն F1։",
        "model_policy": "Մոդելն ընտրվել է ըստ ուսուցման OOF-ի առավելագույն recall-ի՝ precision ≥ {target:.0%} պայմանով։",
        "recall_model_policy": "Մոդելն ընտրվել է ըստ ուսուցման OOF-ի առավելագույն precision-ի՝ recall ≥ {target:.0%} պայմանով։",
        "candidate_recall": "OOF recall",
        "candidate_precision": "OOF precision",
        "candidate_threshold": "Շեմ",
        "baseline_summary": "Դասակարգչի սկզբնական որոշման կանոն (ելակետային)",
        "tuned_summary": "Թեստային չափանիշներ ընտրված շեմով",
        "test_confusion": "Թեստային ընտրանքի դասակարգումներ",
        "metric_labels": {
            "auprc": "AUPRC",
            "roc_auc": "ROC-AUC",
            "balanced_accuracy": "Հավասարակշռված ճշտություն",
            "f1": "F1",
            "mcc": "MCC",
            "precision": "Ճշգրտություն (precision)",
            "recall": "Հայտնաբերման ամբողջականություն (recall)",
        },
        "confusion_labels": {
            "true_negatives": "Ճիշտ բացասականներ",
            "false_positives": "Կեղծ դրականներ",
            "false_negatives": "Կեղծ բացասականներ",
            "true_positives": "Ճիշտ դրականներ",
        },
        "model_missing": (
            "Ուսուցանված մոդելը չի գտնվել։ Կանխատեսումները միացնելու "
            "համար ավելացրեք պիտակավորված տվյալների հավաքածուն և README-ում "
            "նշված հրամանով գործարկեք ուսուցումը։"
        ),
        "dataset_missing": (
            "Միացությունների տեղական ցանկը հասանելի չէ։ Կարող եք "
            "ձեռքով մուտքագրել SMILES տողը։"
        ),
        "dataset_count": "Հասանելի միացություններ տվյալաշարում՝ {count:,}։",
        "select_compound": "Միացության SMILES",
        "select_placeholder": "Մուտքագրեք որոնման տեքստը",
        "enter_new": "Մուտքագրել նոր SMILES",
        "choose_existing": "Ընտրել տվյալաշարից",
        "list_title": "Տվյալաշարի բոլոր միացությունները (ըստ SMILES-ի)",
        "table_columns": {
            "compound_id": "Միացության ID",
            "smiles": "SMILES",
            "label": "Հղման պիտակ (1=արգելակող, 0=չարգելակող)",
            "source_split": "Սկզբնական բաժին",
        },
        "smiles_label": "Միացության SMILES",
        "placeholder": "Օրինակ՝ CCO",
        "submit": "Ուսումնասիրել մոլեկուլը",
        "invalid_smiles": "Մուտքագրեք վավեր SMILES տող։",
        "molecule": "Մոլեկուլ",
        "properties": "Հաշվարկված հատկություններ",
        "properties_intro": (
            "Սրանք մոլեկուլի կառուցվածքից հաշվարկված գնահատականներ են, ոչ "
            "թե լաբորատոր չափումներ։ Դրանք նկարագրում են ընդհանուր "
            "հատկություններ և ինքնուրույն չեն որոշում hERG-ի վրա ազդեցությունը։"
        ),
        "property_label": "Հատկություն",
        "value_label": "Արժեք",
        "meaning_label": "Ինչ է նշանակում",
        "prediction": "Կանխատեսում",
        "inhibitor": "Հնարավոր hERG արգելակիչ",
        "non_inhibitor": "Կանխատեսմամբ hERG արգելակիչ չէ",
        "score": "Մոդելի գնահատականը արգելակման համար",
        "descriptors": {
            "Molecular weight (Da)": "Մոլեկուլային զանգված (Դա)",
            "cLogP": "cLogP",
            "TPSA (A^2)": "TPSA (Ա²)",
            "Hydrogen-bond donors": "Ջրածնային կապի դոնորներ",
            "Hydrogen-bond acceptors": "Ջրածնային կապի ակցեպտորներ",
            "Rotatable bonds": "Պտտվող կապեր",
        },
        "descriptor_meanings": {
            "Molecular weight (Da)": (
                "Մոլեկուլի ընդհանուր զանգվածը՝ դալտոններով (Դա)։"
            ),
            "cLogP": (
                "Ցույց է տալիս հաշվարկված նախընտրությունը յուղային կամ "
                "ջրային միջավայրի նկատմամբ։ Ավելի բարձր արժեքը սովորաբար "
                "նշանակում է ավելի յուղասեր մոլեկուլ, բայց սա լուծելիության "
                "ուղղակի չափում չէ։"
            ),
            "TPSA (A^2)": (
                "Մոլեկուլի բևեռային մասերի հաշվարկված մակերեսը՝ քառակուսի "
                "անգստրոմներով։ Բարձր արժեքը հաճախ կապված է բջջային "
                "թաղանթով պասիվ անցման նվազման հետ, բայց դա հաստատուն կանոն չէ։"
            ),
            "Hydrogen-bond donors": (
                "Այն տեղերի քանակը, որոնք կարող են ջրածնի ատոմ տալ "
                "ջրածնային կապի համար։"
            ),
            "Hydrogen-bond acceptors": (
                "Այն տեղերի քանակը, որոնք կարող են ընդունել ջրածնային կապի "
                "ջրածնի ատոմը։"
            ),
            "Rotatable bonds": (
                "Պտտվել կարողացող կապերի մոտավոր քանակը․ դրանց ավել լինելը "
                "կարող է նշանակել ավելի ճկուն մոլեկուլ։"
            ),
        },
    },
    "Русский": {
        "title": "Прогноз ингибирования hERG",
        "page_navigation": "Страница приложения",
        "evaluation_page": "Оценка модели",
        "feature_page": "Исследование признаков",
        "assessment_page": "О проекте",
        "molecule_page": "Выбрать молекулу",
        "workflow_cards": [
            ("⚗️", "1. Ввод химического соединения", "Текстовый формат SMILES"),
            (
                "⚛️",
                "2. Анализ химической структуры",
                "Morgan fingerprints и 6 дескрипторов",
            ),
            ("🧠", "3. Модель машинного обучения", "Random Forest · 600 деревьев"),
        ],
        "workflow_threshold": "Порог решения: {threshold:.6f}",
        "workflow_outcomes": [
            ("✓", "Inhibitor", "Прогноз: возможный блокатор", "positive"),
            ("⊖", "Non-inhibitor", "Прогноз: неблокатор", "negative"),
        ],
        "assessment_diagrams": {
            "dataset": {
                "kind": "stats",
                "items": [
                    ("13 445", "Соединений", "Весь набор данных"),
                    ("6 727", "Неблокаторов", "Метка 0"),
                    ("6 718", "Блокаторов", "Метка 1"),
                ],
            },
            "evaluation": {
                "kind": "split",
                "total": ("13 445", "Все молекулы набора данных"),
                "branches": [
                    ("10 765", "Development", "До 5 фолдов StratifiedGroupKFold"),
                    ("2 680", "Отложенный test", "Для итоговой оценки"),
                ],
                "note": "Соединения с одинаковым Murcko scaffold остаются в одной части. Test уже просматривался в предыдущих экспериментах.",
            },
            "threshold": {
                "kind": "flow",
                "items": [
                    ("Training OOF scores", "Для каждой молекулы score рассчитала модель, которая не обучалась на ней."),
                    ("Выбрать правило", "Достичь не менее 90% pooled recall, затем максимизировать precision."),
                    ("Зафиксировать threshold", "{threshold:.6f}; выбран только по training OOF."),
                    ("Оценить", "Применить фиксированное правило к отложенному test."),
                ],
            },
            "results": {
                "kind": "stats",
                "items": [
                    ("73,82%", "Precision", "Среди названных блокаторами — сколько верны"),
                    ("90,76%", "Recall", "Сколько реальных блокаторов найдено"),
                    ("432", "Ложных тревог", "Неблокатор ошибочно назван блокатором"),
                    ("124", "Пропущено", "Блокатор ошибочно назван неблокатором"),
                ],
            },
            "features": {
                "kind": "bars",
                "note": "Исследование признаков: OOF precision при pooled recall ≥90%",
                "maximum": 80,
                "items": [
                    ("Только шесть дескрипторов", 62.52),
                    ("Только Morgan fingerprint", 69.47),
                    ("Morgan + шесть дескрипторов", 72.20),
                    ("Morgan + дескрипторы + три счётчика", 71.89),
                    ("Count Morgan + шесть дескрипторов", 72.60),
                ],
            },
            "external_validation": {
                "kind": "stats",
                "items": [
                    ("285 545", "Scaffold-disjoint", "13 021 блокатор · распространённость 4,56%"),
                    ("8,95%", "Precision текущего порога", "Постфактум · 95% ДИ: 8,66%–9,26%"),
                    ("68,86%", "Recall текущего порога", "Постфактум · 95% ДИ: 67,73%–70,02%"),
                    ("0,7455", "ROC-AUC", "Average Precision: 0,1510"),
                    ("126 / 155", "Метки совпали", "У 29 общих структур метки различались"),
                ],
            },
            "external_diagnosis": {
                "kind": "table",
                "columns": ["Интервал assay-значения", "Соединения", "Доля"],
                "items": [
                    ("≤ -80 (положительные)", "682", "74,63% найдено"),
                    ("(-80, -60] (положительные)", "7 798", "70,98% найдено"),
                    ("(-60, -50) (положительные)", "4 541", "64,35% найдено"),
                    ("[-50, -40) (отрицательные)", "6 299", "57,91% ложноположительных"),
                    ("[-40, 0) (отрицательные)", "112 551", "40,07% ложноположительных"),
                    ("≥ 0 (отрицательные)", "153 674", "27,62% ложноположительных"),
                ],
            },
            "glossary": {
                "kind": "glossary",
                "items": [
                    ("SMILES", "Краткая текстовая запись структуры молекулы."),
                    ("Fingerprint", "Список чисел, показывающий наличие небольших структурных фрагментов."),
                    ("Дескриптор", "Число, описывающее свойство молекулы, например массу."),
                    ("Scaffold", "Основной каркас молекулы; похожие каркасы помещаются в одну группу."),
                    ("OOF score", "Оценка обучающей молекулы моделью, которая не обучалась на ней."),
                    ("Threshold / порог", "Граница score, по которой молекулу относят к блокаторам или нет."),
                    ("Precision", "Доля реальных блокаторов среди отмеченных моделью."),
                    ("Recall", "Доля найденных моделью среди всех реальных блокаторов."),
                    ("Ablation", "Убрать признак и сравнить результат; это показывает связь, но не причину."),
                    ("Average Precision", "Сводная оценка того, насколько хорошо модель ставит блокаторы выше неблокаторов при разных порогах."),
                    ("ROC-AUC", "Как часто score блокатора выше score неблокатора при разных порогах."),
                    ("F1-score", "Одна оценка, которая объединяет precision и recall."),
                    ("MCC", "Сбалансированная сводка правильных и ошибочных прогнозов от -1 до 1."),
                    ("Balanced accuracy", "Среднее значение правильного распознавания каждого класса."),
                ],
            },
        },
        "structure_explorer": {
            "title": "Изучим структуру молекулы",
            "intro": (
                "Это пример аминфенола только для объяснения, а не соединение "
                "из набора данных или прогноз модели. Выберите атом и радиус, "
                "чтобы увидеть соседний фрагмент Morgan."
            ),
            "groups_note": (
                "Здесь N — азот аминогруппы (–NH₂), O — кислород "
                "гидроксильной группы (–OH), а шестиугольник — ароматическое "
                "углеродное кольцо. Неявные атомы водорода не показаны."
            ),
            "atom_select": "Номер атома для изучения",
            "radius_select": "Радиус Morgan",
            "atom_names": {"N": "N — азот", "O": "O — кислород", "C": "C — углерод"},
            "selected_atom_note": "Выбран: {index} — {atom}",
            "radius_names": {
                0: "0 — сам атом",
                1: "1 — на расстоянии одной связи",
                2: "2 — на расстоянии до двух связей",
            },
            "environment_caption": (
                "Оранжевый — выбранный центральный атом; синий — соседи в "
                "радиусе {radius}. Номера атомов показаны рядом со структурой."
            ),
            "bit_summary": (
                "Соответствующие hashed bit Morgan: **{bits}** · Binary "
                "Morgan отмечает наличие bit (1), Count Morgan хранит "
                "hashed-число появлений выбранного bit ({count})."
            ),
            "hash_note": (
                "Fingerprint модели содержит 2 048 позиций. Из-за хеширования "
                "разные структурные фрагменты иногда попадают в одну позицию, "
                "поэтому Count Morgan не всегда означает точное число одной "
                "химической группы."
            ),
            "interpretation_note": (
                "Подсветка показывает только способ кодирования; она не "
                "доказывает, что эти атомы вызывают ингибирование hERG или "
                "определили прогноз модели."
            ),
            "descriptor_title": "Шесть дескрипторов всей молекулы",
            "descriptor_intro": (
                "Эти значения описывают всю молекулу-пример, а не только "
                "подсвеченный фрагмент. Это расчетные оценки, а не "
                "лабораторные измерения."
            ),
        },
        "assessment_content": """## 1. Что это за проект?

**hERG Inhibition Prediction** — проект машинного обучения, который по строке SMILES оценивает, может ли химическое соединение ингибировать ионный канал hERG. Канал участвует в регулировании электрических сигналов в клетках сердца, поэтому его ингибирование важно учитывать в исследованиях безопасности лекарств. Это предварительный исследовательский скрининг, а не лабораторное измерение или медицинское заключение.

## 2. Как это работает?

<!-- workflow_diagram -->

**Шаг 2 вкратце:** RDKit преобразует SMILES в структуру молекулы, затем вычисляет Morgan fingerprint и шесть дескрипторов. Эти числовые признаки передаются модели.

<!-- molecule_concepts -->

## 3. Данные

Используется набор hERG из работы Karim et al. ([dataset](https://huggingface.co/datasets/jablonkagroup/herg_karim_et_al)). В строке есть `compound_id`, `smiles`, бинарная `label` и исходное поле `source_split`.

<!-- assessment:dataset -->

До обучения проверены пропуски, неправильные или пустые SMILES, дубликаты структур и противоречивые метки; проблем в этих проверках не обнаружено. Сравнение canonical SMILES не является полной стандартизацией солей, протонирования и таутомеров.

## 4. Как представлена молекулярная структура?

Используются два типа признаков:

- **Morgan fingerprint:** radius 2, 2 048 бит, кодирующих локальные структурные фрагменты.
- **Шесть дескрипторов:** Molecular Weight, cLogP, TPSA, H-bond Donors, H-bond Acceptors и Rotatable Bonds.

Всего модель получает **2 054 признака**. Дескрипторы описывают структуру, но сами по себе не доказывают биологическую причинность.

## 5. Выбор модели

Проверялись Random Forest, Extra Trees, Support Vector Machine (SVM) и разные варианты представления признаков. В текущем demo используется **Random Forest на 600 деревьев с балансировкой классов**. Это выбранный вариант среди протестированных настроек, а не утверждение, что Random Forest всегда лучше.

Упрощённая аналогия: представьте 600 деревьев решений, каждое оценивает соединение, а затем их голоса объединяются в один прогноз. Это именно деревья, а не независимые эксперты.

## 6. Схема оценки

Данные разделены по scaffold: одинаковый Murcko scaffold не попадает одновременно в development и отложенный test. Это снижает риск завышенной оценки из-за очень похожих структур по обе стороны разбиения. Каждый OOF score вычислен моделью, которая не обучалась на данном соединении или его scaffold.

<!-- assessment:evaluation -->

Test уже просматривался в предыдущих экспериментах, поэтому последние сравнения являются описательными, а не новой независимой проверкой.

## 7. Выбор threshold

Текущая цель: **не менее 90% recall на объединённых OOF-прогнозах обучения, затем максимальный precision**. При выбранном пороге training OOF precision составил **72,20%**, recall — **90,03%**. Порог выбран только по training OOF score. Цель 90% — проектный выбор, а не универсальный научный стандарт; она не гарантируется в каждом фолде или для будущих молекул. Поиск большего числа ингибиторов обычно увеличивает число ложных тревог.

<!-- assessment:threshold -->

## 8. Результаты на отложенном test

<!-- assessment:results -->

При выбранном пороге модель нашла **90,76%** ингибиторов в test; precision составила **73,82%**. **124 false negatives** — настоящие ингибиторы, пропущенные при этом threshold. Precision — доля правильных ответов среди положительных прогнозов, а не общая accuracy. Demo использует модель, переобученную на всех данных, поэтому её прогнозы не являются результатами held-out test.

Другие метрики test: **Average Precision 0.9015**, **ROC-AUC 0.8957**, **F1-score 0.8142**, **MCC 0.6010**, **balanced accuracy 0.7924**.

## 9. Эксперименты с признаками и наиболее важный эффект

Текущая цель исследования признаков — pooled recall не ниже 90% на обучающих OOF с последующей максимизацией precision. Count Morgan занял первое место на OOF (**72,60% precision, 90,03% recall**) против binary baseline (**72,20%, 90,03%**). При исключении cLogP precision снизился сильнее всего: с 72,20% до 71,13%.

<!-- assessment:features -->

На ранее проверенной held-out тестовой выборке Count Morgan получил **74,42% precision и 90,83% recall** (419 ложноположительных, 123 пропущенных), а binary baseline — **73,82% и 90,76%** (432 / 124). Разница небольшая и описательная: это не независимое подтверждение и не доказательство, что выигрыш превышает шум. Count Morgan — кандидат для новой внешней проверки, а не доказанное улучшение.

## 10. Что ещё создано

- **14 Jupyter notebooks** для анализа данных, сравнения моделей и признаков, выбора threshold и разбора ошибок.
- **Streamlit-приложение** на армянском, английском и русском: ввод SMILES, изображение структуры, вычисленные свойства и прогноз.
- **57 автоматизированных тестов** для обработки данных, модели, сохранения результатов и функций приложения.

## 11. Внешняя проверка: TDC hERG Central

Модель ретроспективно оценена на отдельном наборе assay hERG Central: **306 893** исходные записи. Согласно правилу источника, положительная метка означает `hERG_at_10uM < -50`. Проверены некорректные структуры и противоречивые метки; удалены **14 дубликатов структур** и **155 точных структур**, уже встречавшихся в обучающих данных Karim. Ниже основной результат для более строгой выборки без общих Murcko scaffold с обучением. При текущем пороге **0.363303** в этой ранее изученной выборке precision составляет **8,95%**, recall — **68,86%**. Это постфактум-пересчёт, а не новая независимая проверка.

<!-- assessment:external_validation -->

При текущем пороге на scaffold-disjoint выборке модель нашла **8 966** блокаторов, дала **91 202 ложных тревоги** и пропустила **4 055** блокаторов. Precision составляет **8,95%** (95% scaffold-bootstrap ДИ **8,66%–9,26%**), recall — **68,86%** (**67,73%–70,02%**). Average Precision (**0.1510**) выше распространённости положительного класса 4,56%, ROC-AUC — **0.7455**; эти метрики ранжирования не зависят от порога. При прежнем пороге **0.642487** на той же выборке precision была **25,62%**, recall — **13,19%**: ложных тревог было меньше, но пропускалось гораздо больше ингибиторов. Различия assay и распространённости классов могут влиять, но сравнение не устанавливает причину.

В обучающей выборке классы почти сбалансированы (**49,97% блокаторов**), а во внешней положительную метку имеют лишь **4,56%** соединений. Такой сдвиг распространённости может заметно снизить precision. Внешняя выборка уже изучалась, поэтому результаты для нового порога являются постфактум-диагностикой.

Из **155 одинаковых структур** в обоих исходных наборах метки совпали в **126 случаях (81,29%)** и различались в **29**. Эти структуры исключены из внешней оценки. Расхождение показывает, что метки двух наборов не полностью взаимозаменяемы, но эта небольшая выборка не объясняет все ошибки и не устанавливает причину различий.

При текущем пороге модель нашла **74,63%** положительных соединений в диапазоне assay-значения `≤ -80`, **70,98%** в `(-80, -60]` и **64,35%** в `(-60, -50)`. False-positive rate для отрицательных соединений составил **57,91%** в `[-50, -40)`, **40,07%** в `[-40, 0)` и **27,62%** при `≥ 0`. Это показывает компромисс: более высокий recall сопровождается большим числом ложноположительных результатов.

<!-- assessment:external_diagnosis -->

Для сравнения: набор без точных совпадений структур (но с возможными общими scaffold) содержит **306 724** соединения: при текущем пороге precision **8,98%**, recall **68,72%**, Average Precision **0.1526**, ROC-AUC **0.7505**. TDC указывает, что лицензия набора не уточнена, поэтому данные не распространяются с проектом. Это ретроспективный benchmark, а не подтверждение клинической или лабораторной эффективности.

## Термины простыми словами

<!-- assessment:glossary -->

**Итог:** проект создаёт инструмент предварительного поиска возможных блокаторов hERG с целью recall ≥90% на training OOF и максимального precision при этом условии. Эффект cLogP изучался в историческом исследовании признаков. При текущем пороге постфактум-проверка показала более высокий recall, но резкое снижение precision; этот набор уже изучался и не является независимым подтверждением. Нужны анализ различий assay и дополнительные независимые данные.""",
        "intro": (
            "Изучите молекулу по ее строке SMILES и получите прогноз "
            "ингибирования hERG после обучения модели."
        ),
        "notice": (
            "Эта учебная модель не заменяет экспериментальную проверку "
            "или медицинскую оценку."
        ),
        "model_ready": "Обученная модель hERG готова.",
        "evaluation_title": "Оценка модели (отложенная scaffold-тестовая выборка)",
        "evaluation_intro": (
            "Модель проверяется на соединениях, отложенных отдельно от "
            "выбора модели. Соединения с родственными молекулярными "
            "scaffold остаются в одной выборке."
        ),
        "split_summary": (
            "Данные разработки: {train_size:,} соединений · Итоговый тест: "
            "{test_size:,} соединений · Кросс-валидация только на обучении: "
            "{folds} фолдов"
        ),
        "results_title": "Итоговые результаты теста с выбранным порогом",
        "ap_help": (
            "Average Precision показывает, насколько хорошо модель ранжирует "
            "ингибиторы выше неингибиторов при разных порогах. Чем выше, тем лучше."
        ),
        "roc_help": (
            "ROC-AUC измеряет, насколько хорошо модель ставит ингибитор выше "
            "неингибитора при разных порогах. 0.5 — случайный уровень; "
            "1.0 — идеальный."
        ),
        "precision_help": (
            "Доля соединений, отмеченных моделью как ингибиторы, которые "
            "действительно были ингибиторами в тестовой выборке."
        ),
        "recall_help": (
            "Доля всех реальных ингибиторов тестовой выборки, найденных моделью."
        ),
        "confusion_title": "Результаты классификации тестовой выборки",
        "confusion_intro": (
            "Ниже сравниваются исходное правило классификатора и выбранный "
            "порог. Ложноотрицательный результат — пропущенный ингибитор."
        ),
        "default_rule": "Исходное правило",
        "selected_rule": "Выбранный порог",
        "presenter_notes": "Подсказки для презентации",
        "presenter_script": (
            "Можно сказать: «Для итоговой проверки мы отложили "
            "{test_size:,} соединений, разделив выборки по молекулярным "
            "scaffold. Порог выбирался только на обучающих данных. На "
            "отложенном тесте {precision:.1%} соединений, отмеченных моделью "
            "как ингибиторы, действительно были ингибиторами; модель нашла "
            "{recall:.1%} всех ингибиторов. При этом пороге было пропущено "
            "{false_negatives:,} ингибиторов»."
        ),
        "presenter_caveat": (
            "Важно: показанные результаты получены на отложенной тестовой "
            "выборке. Для интерактивной демонстрации сохраненная модель "
            "затем переобучается на всём наборе данных, поэтому прогнозы для "
            "соединений из списка не являются независимыми тестовыми "
            "результатами. Оценка модели — не лабораторное измерение и не "
            "клиническое заключение."
        ),
        "technical_details": "Технические детали и сравнение моделей",
        "feature_study_title": "Какая информация помогает находить блокаторы hERG?",
        "feature_study_intro": (
            "Мы сравнили 11 способов описать одни и те же молекулы для модели. "
            "Цель: находить не менее 90 из каждых 100 известных блокаторов "
            "в обучающих проверках, а затем свести к минимуму ложные тревоги. "
            "Сама модель не менялась: Random Forest из 600 деревьев."
        ),
        "feature_study_note": (
            "Цель 90% рассчитана по всем пяти обучающим проверкам вместе; "
            "в отдельной проверке результат может быть ниже. Отдельная "
            "тестовая выборка уже использовалась в предыдущих экспериментах, "
            "поэтому результат показателен, но не является независимым подтверждением."
        ),
        "feature_study_terms_title": "Термины простыми словами",
        "feature_study_glossary": (
            "- **Признак:** информация о молекуле, которую модель использует "
            "для прогноза.\n"
            "- **Fingerprint:** представьте список-проверку небольших частей "
            "молекулы. Метод Morgan рассматривает каждый атом и его соседей, "
            "находит такие части и переводит их в числа.\n"
            "- **Binary Morgan:** список «есть или нет». Если часть "
            "встречается хотя бы один раз — ставится 1, если её нет — 0. "
            "Повторения не меняют эту отметку.\n"
            "- **Count Morgan:** для тех же типов частей записывает, сколько "
            "раз каждая встречается. Например, если часть повторяется 3 раза, "
            "записывается 3, а не просто 1.\n"
            "- **Шесть рассчитанных свойств молекулы (дескрипторы):** "
            "молекулярная масса, cLogP (предпочтение масляной или водной "
            "среды), TPSA (площадь полярной поверхности), число доноров и "
            "акцепторов водородных связей, а также число вращаемых связей.\n"
            "- **Recall:** доля всех настоящих блокаторов, найденных моделью. "
            "Цель — не менее 90% по совокупности обучающих проверок.\n"
            "- **Precision:** доля настоящих блокаторов среди соединений, "
            "которые модель отметила как блокаторы. Чем выше показатель, "
            "тем меньше ложных тревог.\n"
            "- **OOF-проверка:** учебная проверка на обучающих данных: каждое "
            "соединение оценивает модель, которая не обучалась на нём.\n"
            "- **Порог:** граница оценки модели, выше которой соединение "
            "считается возможным блокатором. Снижение порога обычно помогает "
            "найти больше блокаторов, но увеличивает число ложных тревог."
        ),
        "feature_study_literature_title": "Опубликованное исследование (научный контекст)",
        "feature_study_winner": "Лучший вариант в обучающих проверках",
        "feature_study_test": "Проверка на отдельной тестовой выборке",
        "feature_test_comparison": "Отдельный тест: новый и текущий варианты",
        "feature_test_model": "Информация для модели",
        "feature_test_fp": "Ложноположительные",
        "feature_test_fn": "Пропущенные ингибиторы",
        "feature_baseline_name": "Текущая Binary Morgan + шесть дескрипторов",
        "feature_study_test_caveat": (
            "На этом тесте Count Morgan немного опередил текущий вариант: "
            "нашёл 90,83% блокаторов против 90,76% и дал на 13 ложных тревог "
            "меньше. Но тест уже использовался ранее, поэтому эта разница "
            "не доказывает, что новый вариант действительно лучше."
        ),
        "feature_study_missing": (
            "Результаты исследования признаков недоступны. Запустите "
            "`python -m src.feature_study`, чтобы создать их."
        ),
        "feature_candidate": "Признаки",
        "feature_oof_precision": "Верные сигналы (precision)",
        "feature_oof_recall": "Найденные настоящие блокаторы (recall)",
        "feature_candidates_compared": "Сравнено вариантов",
        "feature_threshold": "Порог оценки",
        "feature_oof_missed": "Пропущено в обучающих проверках",
        "feature_fold_recall": "Доля найденных в каждой проверке",
        "feature_study_takeaway": (
            "Проще говоря: вариант «{candidate}» нашёл {winner_recall:.2%} известных "
            "блокаторов в обучающих проверках, а {winner_precision:.2%} его "
            "сигналов оказались верными. Текущий вариант нашёл "
            "{baseline_recall:.2%}, при этом {baseline_precision:.2%} его "
            "сигналов были верными. На ранее проверенной тестовой выборке "
            "вариант «{candidate}» нашёл {test_recall:.2%} блокаторов, а "
            "{test_precision:.2%} сигналов были верными. Чтобы подтвердить "
            "небольшую разницу, нужны новые независимые тестовые данные."
        ),
        "feature_candidates": {
            "Count Morgan + six descriptors": "Count Morgan + шесть дескрипторов",
            "Binary Morgan + six descriptors + three structural counts": (
                "Binary Morgan + 6 дескрипторов + 3 структурных счётчика"
            ),
            "Binary Morgan + six descriptors": "Binary Morgan + шесть дескрипторов",
            "Without TPSA (A^2)": "Без TPSA",
            "Without Hydrogen-bond acceptors": "Без акцепторов водородных связей",
            "Without Rotatable bonds": "Без вращаемых связей",
            "Without Molecular weight (Da)": "Без молекулярной массы",
            "Without Hydrogen-bond donors": "Без доноров водородных связей",
            "Without cLogP": "Без cLogP",
            "Binary Morgan only": "Только Binary Morgan",
            "Six descriptors only": "Только шесть дескрипторов",
        },
        "feature_chart_precision": "Верные сигналы в обучающих проверках",
        "feature_study_sections": [
            {
                "title": "1. Начинаем с Binary Morgan + 6 дескрипторов",
                "compare": (
                    "Это исходный вариант: Binary Morgan fingerprint и все "
                    "6 дескрипторов вместе. Затем повторяем проверку шесть "
                    "раз, каждый раз убирая один тип дескриптора (например, "
                    "cLogP), но оставляя fingerprint и остальные 5. Убирается "
                    "весь такой входной столбец для всех молекул, а не одно "
                    "значение у одной молекулы."
                ),
                "finding": (
                    "При той же цели recall исключение cLogP дало наибольшее "
                    "снижение precision: с 72.20% до 71.13%. Удаление каждого "
                    "из остальных дескрипторов тоже снизило precision."
                ),
            },
            {
                "title": "2. Fingerprint, дескрипторы или оба вида?",
                "compare": (
                    "Сравниваем только структурный fingerprint, только шесть "
                    "рассчитанных свойств молекулы и их сочетание."
                ),
                "finding": (
                    "При той же цели recall комбинация дала 72.20% OOF "
                    "precision, только fingerprint — 69.47%, а только "
                    "дескрипторы — 62.52%."
                ),
            },
            {
                "title": "3. Помогают ли три дополнительных подсчёта?",
                "compare": (
                    "Сравниваем текущий вариант с тем, который дополнительно "
                    "считает кольца, ароматические кольца и атомы азота."
                ),
                "finding": (
                    "Три дополнительных счётчика дали 71.89% OOF precision "
                    "против 72.20% у binary baseline."
                ),
            },
            {
                "title": "4. Binary Morgan и Count Morgan",
                "compare": (
                    "Оба используют Morgan fingerprint и те же 6 дескрипторов. "
                    "Binary Morgan отмечает, встречается ли фрагмент хотя бы "
                    "раз; Count Morgan также считает число его повторений."
                ),
                "finding": (
                    "Count Morgan достиг 72.60% OOF precision при 90.03% "
                    "recall, тогда как binary Morgan дал 72.20% precision "
                    "при тех же 90.03% recall. Результат теста описательный."
                ),
            },
        ],
        "feature_chart_x": "OOF precision",
        "feature_chart_y": "Набор признаков",
        "feature_study_caveat": (
            "Важно: 90% — общий результат пяти обучающих проверок, а не "
            "гарантия для каждой проверки или будущих молекул. Отдельная "
            "тестовая выборка уже использовалась в предыдущей работе."
        ),
        "feature_study_literature": (
            "**Опубликованный ориентир (CardioTox net, Karim et al., 2021):** "
            "лучшая внутренняя ансамблевая модель авторов при 10-fold CV "
            "показала ROC-AUC 0.930, precision (PPV) 0.871, recall "
            "(sensitivity) 0.864 и MCC 0.720. На трёх внешних выборках "
            "precision составил 0.893, 0.455 и 0.113, recall — 0.833, "
            "0.909 и 0.794. Их протокол разбиения отличается от нашей "
            "scaffold CV, поэтому это контекст, а не прямое сравнение. "
            "Это исследование признаков нацелено на recall не ниже 90% на "
            "обучающих OOF, затем максимизирует precision. "
            "[Статья](https://pmc.ncbi.nlm.nih.gov/articles/PMC8365955/)."
        ),
        "selected_metrics": "Метрики теста с выбранным порогом",
        "default_metrics": "Метрики теста с исходным правилом",
        "selected_model": "Выбранная модель: {model}",
        "cv_summary": "Scaffold CV AUPRC (среднее +/- SD), фолды: {folds}",
        "cv_model": "Модель",
        "cv_auprc_mean": "Среднее AUPRC",
        "cv_auprc_std": "SD AUPRC",
        "test_summary": "Метрики итоговой тестовой выборки",
        "threshold_summary": "Порог: {threshold:.6f} (выбран на обучающей scaffold-CV)",
        "precision_policy": "Политика: precision на обучающей CV не ниже {target:.0%}, затем максимум recall. Цель не гарантирована для новых соединений.",
        "recall_policy": "Политика: максимизировать precision на обучающих OOF при recall не ниже {target:.0%}. Цель не гарантирована для новых соединений.",
        "f1_policy": "Политика: максимум F1 на обучающей CV.",
        "model_policy": "Модель выбрана по максимуму recall на обучающих OOF при precision ≥ {target:.0%}.",
        "recall_model_policy": "Модель выбрана по максимуму precision на обучающих OOF при recall ≥ {target:.0%}.",
        "candidate_recall": "OOF recall",
        "candidate_precision": "OOF precision",
        "candidate_threshold": "Порог",
        "baseline_summary": "Исходное правило классификатора (базовый вариант)",
        "tuned_summary": "Тестовые метрики с выбранным порогом",
        "test_confusion": "Классификация тестовой выборки",
        "metric_labels": {
            "auprc": "AUPRC",
            "roc_auc": "ROC-AUC",
            "balanced_accuracy": "Сбалансированная точность",
            "f1": "F1",
            "mcc": "MCC",
            "precision": "Точность (precision)",
            "recall": "Полнота (recall)",
        },
        "confusion_labels": {
            "true_negatives": "Истинно отрицательные",
            "false_positives": "Ложноположительные",
            "false_negatives": "Ложноотрицательные",
            "true_positives": "Истинно положительные",
        },
        "model_missing": (
            "Обученная модель не найдена. Добавьте размеченный набор данных "
            "и запустите команду обучения из README, чтобы включить прогноз."
        ),
        "dataset_missing": (
            "Локальный список соединений недоступен. Вы по-прежнему можете "
            "ввести SMILES вручную."
        ),
        "dataset_count": "Соединений в наборе данных: {count:,}.",
        "select_compound": "SMILES соединения",
        "select_placeholder": "Введите запрос для поиска",
        "enter_new": "Ввести новое",
        "choose_existing": "Выбрать из набора",
        "list_title": "Все соединения набора (сортировка по SMILES)",
        "table_columns": {
            "compound_id": "ID соединения",
            "smiles": "SMILES",
            "label": "Исходная метка (1=блокер, 0=не блокер)",
            "source_split": "Исходная выборка",
        },
        "smiles_label": "SMILES соединения",
        "placeholder": "Например: CCO",
        "submit": "Изучить молекулу",
        "invalid_smiles": "Введите корректную строку SMILES.",
        "molecule": "Молекула",
        "properties": "Расчетные свойства",
        "properties_intro": (
            "Это оценки, рассчитанные по структуре молекулы, а не "
            "лабораторные измерения. Они описывают общие свойства молекулы "
            "и сами по себе не определяют активность в отношении hERG."
        ),
        "property_label": "Свойство",
        "value_label": "Значение",
        "meaning_label": "Что это значит",
        "prediction": "Прогноз",
        "inhibitor": "Возможный ингибитор hERG",
        "non_inhibitor": "Не классифицировано как ингибитор hERG",
        "score": "Оценка модели для ингибирования",
        "descriptors": {
            "Molecular weight (Da)": "Молекулярная масса (Да)",
            "cLogP": "cLogP",
            "TPSA (A^2)": "TPSA (A^2)",
            "Hydrogen-bond donors": "Доноры водородных связей",
            "Hydrogen-bond acceptors": "Акцепторы водородных связей",
            "Rotatable bonds": "Вращаемые связи",
        },
        "descriptor_meanings": {
            "Molecular weight (Da)": (
                "Общая масса молекулы в дальтонах (Да)."
            ),
            "cLogP": (
                "Расчетное предпочтение масляной или водной среды. Более "
                "высокое значение обычно означает, что молекула лучше "
                "взаимодействует с масляной средой; это не прямое измерение "
                "растворимости."
            ),
            "TPSA (A^2)": (
                "Расчетная площадь полярных частей молекулы в квадратных "
                "ангстремах. Более высокие значения часто связаны с меньшим "
                "пассивным прохождением через клеточные мембраны, но это не "
                "универсальное правило."
            ),
            "Hydrogen-bond donors": (
                "Количество участков, способных отдавать атом водорода "
                "при образовании водородной связи."
            ),
            "Hydrogen-bond acceptors": (
                "Количество участков, способных принимать водородную связь."
            ),
            "Rotatable bonds": (
                "Примерное количество вращающихся связей; большее число "
                "может означать большую гибкость молекулы."
            ),
        },
    },
}
text = translations[language]

def render_workflow_diagram(text, decision_threshold):
    cards = text["workflow_cards"]
    outcomes = text["workflow_outcomes"]
    card_html = []
    for index, (icon, title, subtitle) in enumerate(cards):
        card_html.append(
            '<div class="herg-flow-card">'
            f'<div class="herg-flow-icon">{escape(icon)}</div>'
            f'<div class="herg-flow-title">{escape(title)}</div>'
            f'<div class="herg-flow-subtitle">{escape(subtitle)}</div>'
            "</div>"
        )
        if index < len(cards) - 1:
            card_html.append('<div class="herg-flow-arrow">↓</div>')

    outcome_html = []
    for icon, title, subtitle, variant in outcomes:
        if variant not in {"positive", "negative"}:
            raise ValueError(f"Unknown workflow outcome style: {variant}")
        outcome_html.append(
            f'<div class="herg-flow-outcome {variant}">'
            f'<div class="herg-flow-icon">{escape(icon)}</div>'
            f'<div class="herg-flow-title">{escape(title)}</div>'
            f'<div class="herg-flow-subtitle">{escape(subtitle)}</div>'
            "</div>"
        )

    st.markdown(
        """
<style>
.herg-flow { max-width: 100%; margin: 0.5rem 0 1.25rem; }
.herg-flow-card {
  box-sizing: border-box; width: 100%; padding: 1rem 1.2rem;
  border-radius: 0.75rem; background: #edf3fd; text-align: center;
}
.herg-flow-icon { margin-bottom: 0.25rem; color: #3478f6; font-size: 1.55rem; }
.herg-flow-title { color: #172033; font-size: 1.05rem; font-weight: 650; }
.herg-flow-subtitle { margin-top: 0.18rem; color: #657187; font-size: 0.95rem; }
.herg-flow-arrow { height: 2rem; color: #626b78; font-size: 1.3rem; text-align: center; }
.herg-flow-threshold {
  width: fit-content; max-width: 100%; margin: 0 auto 0.75rem; padding: 0.4rem 0.85rem;
  border: 1px solid #d5deec; border-radius: 999px; color: #34425a;
  background: #f7f9fc; font-size: 0.9rem; text-align: center;
}
.herg-flow-outcomes { display: grid; grid-template-columns: 1fr 1fr; gap: 0.65rem; }
.herg-flow-outcome { box-sizing: border-box; padding: 0.9rem 0.75rem; border-radius: 0.75rem; text-align: center; }
.herg-flow-outcome.positive { background: #e4f4e9; }
.herg-flow-outcome.negative { background: #eff0f2; }
.herg-flow-outcome.positive .herg-flow-icon { color: #16803c; }
.herg-flow-outcome.negative .herg-flow-icon { color: #6b7280; }
@media (max-width: 600px) {
  .herg-flow-outcomes { grid-template-columns: 1fr; }
  .herg-flow-title { font-size: 0.98rem; }
}
</style>
<div class="herg-flow">
"""
        + "".join(card_html)
        + '<div class="herg-flow-arrow">↓</div>'
        + f'<div class="herg-flow-threshold">'
        f'{escape(text["workflow_threshold"].format(threshold=decision_threshold))}'
        "</div>"
        + '<div class="herg-flow-outcomes">'
        + "".join(outcome_html)
        + "</div></div>",
        unsafe_allow_html=True,
    )


def render_assessment_diagram(diagram, decision_threshold=None):
    kind = diagram["kind"]
    if kind == "stats":
        cards = "".join(
            '<div class="assessment-card">'
            f'<strong>{escape(value)}</strong>'
            f'<span class="assessment-label">{escape(label)}</span>'
            f'<span class="assessment-detail">{escape(detail)}</span>'
            "</div>"
            for value, label, detail in diagram["items"]
        )
        content = f'<div class="assessment-grid">{cards}</div>'
    elif kind == "split":
        value, label = diagram["total"]
        branches = "".join(
            '<div class="assessment-card">'
            f'<strong>{escape(value)}</strong>'
            f'<span class="assessment-label">{escape(label)}</span>'
            f'<span class="assessment-detail">{escape(detail)}</span>'
            "</div>"
            for value, label, detail in diagram["branches"]
        )
        content = (
            '<div class="assessment-split">'
            '<div class="assessment-card assessment-total">'
            f'<strong>{escape(value)}</strong>'
            f'<span class="assessment-label">{escape(label)}</span></div>'
            '<div class="assessment-down">↓</div>'
            f'<div class="assessment-grid">{branches}</div>'
            f'<p class="assessment-note">{escape(diagram["note"])}</p>'
            "</div>"
        )
    elif kind == "flow":
        def format_detail(detail):
            if "{threshold:" not in detail:
                return detail
            if decision_threshold is None:
                raise ValueError("A decision threshold is required for this diagram.")
            return detail.format(threshold=decision_threshold)

        steps = "".join(
            '<div class="assessment-step">'
            f'<span class="assessment-step-number">{index}</span>'
            '<div><b>'
            f'{escape(title)}</b>'
            f'<div class="assessment-detail">{escape(format_detail(detail))}</div>'
            "</div></div>"
            for index, (title, detail) in enumerate(diagram["items"], start=1)
        )
        content = f'<div class="assessment-steps">{steps}</div>'
    elif kind == "bars":
        maximum = float(diagram["maximum"])
        if maximum <= 0:
            raise ValueError("Assessment chart maximum must be positive.")
        rows = []
        for label, value in diagram["items"]:
            value = float(value)
            if value < 0:
                raise ValueError("Assessment chart values cannot be negative.")
            width = min(value / maximum * 100, 100)
            rows.append(
                '<div class="assessment-bar-row">'
                f'<div class="assessment-bar-heading"><span>{escape(label)}</span>'
                f'<b>{value:.2f}%</b></div>'
                '<div class="assessment-bar-track"><div class="assessment-bar" '
                f'style="width:{width:.2f}%"></div></div></div>'
            )
        content = (
            f'<p class="assessment-note">{escape(diagram["note"])}</p>'
            f'<div class="assessment-bars">{"".join(rows)}</div>'
        )
    elif kind == "table":
        headers = "".join(
            f"<th>{escape(column)}</th>" for column in diagram["columns"]
        )
        table_rows = "".join(
            "<tr>"
            + "".join(f"<td>{escape(value)}</td>" for value in row)
            + "</tr>"
            for row in diagram["items"]
        )
        content = (
            '<div class="assessment-table-wrap"><table class="assessment-table">'
            f"<thead><tr>{headers}</tr></thead><tbody>{table_rows}</tbody>"
            "</table></div>"
        )
    elif kind == "glossary":
        terms = "".join(
            '<div class="assessment-term">'
            f'<b>{escape(term)}</b><span>{escape(definition)}</span></div>'
            for term, definition in diagram["items"]
        )
        content = f'<div class="assessment-glossary">{terms}</div>'
    else:
        raise ValueError(f"Unknown assessment diagram kind: {kind}")

    st.markdown(content, unsafe_allow_html=True)


def render_molecule_concepts(text):
    explorer = text["structure_explorer"]
    smiles = "Nc1ccc(O)cc1"
    molecule = parse_smiles(smiles)
    if molecule is None:
        raise ValueError("The molecule used for the structure illustration is invalid.")

    bit_info = {}
    AllChem.GetMorganFingerprintAsBitVect(
        molecule, radius=2, nBits=2048, bitInfo=bit_info
    )
    atom_symbols = {
        atom.GetIdx(): atom.GetSymbol() for atom in molecule.GetAtoms()
    }
    st.subheader(explorer["title"])
    st.caption(explorer["intro"])
    image_column, details_column = st.columns([1.5, 1])
    with details_column:
        selected_atom = st.selectbox(
            explorer["atom_select"],
            list(atom_symbols),
            index=1,
            key="assessment_morgan_atom",
        )
        atom_symbol = atom_symbols[selected_atom]
        st.caption(
            explorer["selected_atom_note"].format(
                index=selected_atom,
                atom=explorer["atom_names"].get(atom_symbol, atom_symbol),
            )
        )
        available_radii = sorted({
            radius
            for occurrences in bit_info.values()
            for atom_index, radius in occurrences
            if atom_index == selected_atom
        })
        if not available_radii:
            raise ValueError(
                "No Morgan environments were generated for the selected atom."
            )
        preferred_radius = 2 if 2 in available_radii else max(available_radii)
        radius = st.selectbox(
            explorer["radius_select"],
            available_radii,
            index=available_radii.index(preferred_radius),
            key="assessment_morgan_radius",
        )
        st.caption(explorer["radius_names"][radius])

        matching_bits = sorted(
            bit
            for bit, occurrences in bit_info.items()
            if (selected_atom, radius) in occurrences
        )
        if not matching_bits:
            raise ValueError(
                "The selected Morgan environment has no fingerprint bit."
            )
        count_fingerprint = AllChem.GetHashedMorganFingerprint(
            molecule, radius=2, nBits=2048
        ).GetNonzeroElements()
        st.markdown(
            explorer["bit_summary"].format(
                bits=", ".join(str(bit) for bit in matching_bits),
                count=count_fingerprint.get(matching_bits[0], 0),
            )
        )
        st.caption(explorer["hash_note"])
        st.caption(explorer["interpretation_note"])
        st.code(smiles, language=None)

    environment_bonds = list(
        Chem.FindAtomEnvironmentOfRadiusN(molecule, radius, selected_atom)
    )
    environment_atoms = {selected_atom}
    for bond_index in environment_bonds:
        bond = molecule.GetBondWithIdx(bond_index)
        environment_atoms.update((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
    draw_options = Draw.MolDrawOptions()
    draw_options.addAtomIndices = True
    image = Draw.MolToImage(
        molecule,
        size=(640, 360),
        options=draw_options,
        highlightAtoms=sorted(environment_atoms),
        highlightBonds=environment_bonds,
        highlightColor=(0.35, 0.65, 0.95),
        highlightAtomColors={selected_atom: (1.0, 0.62, 0.24)},
    )
    with image_column:
        st.image(image, use_container_width=True)
        st.caption(explorer["environment_caption"].format(radius=radius))
        st.caption(explorer["groups_note"])

    st.markdown(f"**{explorer['descriptor_title']}**")
    st.caption(explorer["descriptor_intro"])
    descriptors = calculate_descriptors(smiles)
    columns = st.columns(3)
    for index, (name, value) in enumerate(descriptors.items()):
        with columns[index % len(columns)]:
            st.metric(text["descriptors"][name], value)
            st.caption(text["descriptor_meanings"][name])


def render_assessment_content(text, decision_threshold):
    st.markdown(
        """
<style>
.assessment-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:.7rem; margin:.6rem 0 1rem; }
.assessment-card { display:flex; flex-direction:column; gap:.28rem; box-sizing:border-box; padding:1rem; border:1px solid #e0e6ef; border-radius:.8rem; background:#f7f9fc; text-align:center; }
.assessment-card strong { color:#245db5; font-size:1.55rem; }
.assessment-label { color:#202a3a; font-weight:650; }
.assessment-detail,.assessment-note { color:#657187; font-size:.9rem; }
.assessment-split { margin:.7rem 0 1rem; }
.assessment-total { max-width:360px; margin:auto; }
.assessment-down { color:#62718a; font-size:1.35rem; text-align:center; }
.assessment-note { margin:.45rem 0; }
.assessment-steps { display:grid; gap:.55rem; margin:.6rem 0 1rem; }
.assessment-step { display:grid; grid-template-columns:2rem 1fr; align-items:start; gap:.65rem; padding:.75rem .9rem; border-left:3px solid #4f83d1; border-radius:.4rem; background:#f4f7fc; }
.assessment-step-number { display:grid; place-items:center; width:1.7rem; height:1.7rem; border-radius:50%; color:#fff; background:#3478c8; font-weight:700; }
.assessment-bars { display:grid; gap:.7rem; margin:.6rem 0 1rem; }
.assessment-bar-heading { display:flex; justify-content:space-between; gap:1rem; color:#273247; font-size:.92rem; }
.assessment-bar-track { height:.65rem; margin-top:.25rem; overflow:hidden; border-radius:1rem; background:#e9edf4; }
.assessment-bar { height:100%; border-radius:inherit; background:#4d82d0; }
.assessment-table-wrap { width:100%; margin:.65rem 0 1rem; overflow-x:auto; }
.assessment-table { width:100%; border-collapse:collapse; font-size:.9rem; }
.assessment-table th,.assessment-table td { padding:.55rem .65rem; border-bottom:1px solid #e0e6ef; text-align:left; }
.assessment-table th { color:#34425a; background:#f3f6fa; }
.assessment-glossary { display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:.55rem; margin:.6rem 0 1rem; }
.assessment-term { display:grid; gap:.25rem; padding:.75rem; border-radius:.65rem; background:#f7f9fc; }
.assessment-term b { color:#245db5; }
.assessment-term span { color:#4f5c70; font-size:.92rem; }
@media(max-width:600px) { .assessment-bar-heading { font-size:.84rem; } .assessment-card { padding:.8rem; } }
</style>
""",
        unsafe_allow_html=True,
    )
    remaining = text["assessment_content"]
    markers = ("<!-- workflow_diagram -->", "<!-- molecule_concepts -->") + tuple(
        f"<!-- assessment:{name} -->" for name in text["assessment_diagrams"]
    )
    while True:
        positions = [
            (remaining.find(marker), marker)
            for marker in markers
            if marker in remaining
        ]
        if not positions:
            if remaining:
                st.markdown(remaining)
            break
        marker_position, marker = min(positions, key=lambda match: match[0])
        before = remaining[:marker_position]
        if before:
            st.markdown(before)
        remaining = remaining[marker_position + len(marker):]
        if marker == "<!-- workflow_diagram -->":
            render_workflow_diagram(text, decision_threshold)
        elif marker == "<!-- molecule_concepts -->":
            render_molecule_concepts(text)
        else:
            name = marker[len("<!-- assessment:"):-len(" -->")]
            render_assessment_diagram(
                text["assessment_diagrams"][name], decision_threshold
            )


def render_information_page(text, compounds, model_artifact, page):
    st.header(page)
    if page == text["evaluation_page"]:
        st.write(text["intro"])
        st.info(text["notice"])
    if page == text["evaluation_page"] and compounds is None:
        st.warning(text["dataset_missing"])
    elif page == text["evaluation_page"]:
        st.caption(text["dataset_count"].format(count=len(compounds)))
    if page == text["evaluation_page"] and model_artifact is not None:
        st.success(text["model_ready"])
        if "cv_metrics" in model_artifact and "test_metrics" in model_artifact:
            with st.expander(text["evaluation_title"], expanded=True):
                st.write(text["evaluation_intro"])
                st.caption(
                    text["split_summary"].format(
                        train_size=model_artifact["train_size"],
                        test_size=model_artifact["test_size"],
                        folds=model_artifact["cv_folds"],
                    )
                )
                st.write(
                    text["selected_model"].format(
                        model=model_artifact["model_name"]
                    )
                )
                st.subheader(text["results_title"])
                threshold_metrics = model_artifact.get(
                    "threshold_test_metrics", model_artifact["test_metrics"]
                )
                metric_specs = [
                    ("auprc", text["metric_labels"]["auprc"], text["ap_help"]),
                    ("roc_auc", text["metric_labels"]["roc_auc"], text["roc_help"]),
                    (
                        "precision",
                        text["metric_labels"]["precision"],
                        text["precision_help"],
                    ),
                    ("recall", text["metric_labels"]["recall"], text["recall_help"]),
                ]
                available_metrics = [
                    (key, label, help_text)
                    for key, label, help_text in metric_specs
                    if key in threshold_metrics
                ]
                metric_columns = st.columns(len(available_metrics))
                for column, (key, label, help_text) in zip(
                    metric_columns, available_metrics
                ):
                    column.metric(
                        label,
                        f"{threshold_metrics[key]:.1%}",
                        help=help_text,
                    )

                if "decision_threshold" in model_artifact:
                    st.caption(
                        text["threshold_summary"].format(
                            threshold=model_artifact["decision_threshold"]
                        )
                    )
                    policy = model_artifact.get("threshold_selection", {})
                    if policy.get("criterion") == "precision":
                        st.caption(
                            text["precision_policy"].format(
                                target=policy["min_precision"]
                            )
                        )
                    elif policy.get("criterion") == "recall":
                        st.caption(
                            text["recall_policy"].format(
                                target=policy["min_recall"]
                            )
                        )
                    elif policy.get("criterion") == "f1":
                        st.caption(text["f1_policy"])

                selected_confusion = model_artifact.get(
                    "threshold_test_confusion", model_artifact.get("test_confusion", {})
                )
                default_confusion = model_artifact.get("test_confusion", {})
                if selected_confusion:
                    st.subheader(text["confusion_title"])
                    st.caption(text["confusion_intro"])
                    confusion_rows = [
                        {
                            text["test_confusion"]: text["confusion_labels"][key],
                            text["default_rule"]: default_confusion.get(key, 0),
                            text["selected_rule"]: selected_confusion.get(key, 0),
                        }
                        for key in (
                            "true_negatives",
                            "false_positives",
                            "false_negatives",
                            "true_positives",
                        )
                    ]
                    st.dataframe(
                        pd.DataFrame(confusion_rows),
                        use_container_width=True,
                        hide_index=True,
                    )

                if threshold_metrics.get("precision") is not None and threshold_metrics.get("recall") is not None:
                    st.subheader(text["presenter_notes"])
                    st.write(
                        text["presenter_script"].format(
                            test_size=model_artifact["test_size"],
                            precision=threshold_metrics["precision"],
                            recall=threshold_metrics["recall"],
                            false_negatives=selected_confusion.get(
                                "false_negatives", 0
                            ),
                        )
                    )
                    st.warning(text["presenter_caveat"])

            with st.expander(text["technical_details"], expanded=False):
                st.caption(
                    text["cv_summary"].format(folds=model_artifact["cv_folds"])
                )
                cv_rows = [
                    {
                        text["cv_model"]: model_name,
                        text["cv_auprc_mean"]: round(scores["auprc"]["mean"], 3),
                        text["cv_auprc_std"]: round(scores["auprc"]["std"], 3),
                    }
                    for model_name, scores in model_artifact["cv_metrics"].items()
                ]
                st.dataframe(
                    pd.DataFrame(cv_rows),
                    use_container_width=True,
                    hide_index=True,
                )
                if model_artifact.get("selection_metric") in {
                    "recall_at_precision",
                    "precision_at_recall",
                }:
                    selection_metric = model_artifact["selection_metric"]
                    if selection_metric == "recall_at_precision":
                        policy_text = text["model_policy"]
                        target = model_artifact.get(
                            "model_selection_min_precision",
                            model_artifact["threshold_selection"]["min_precision"],
                        )
                    else:
                        policy_text = text["recall_model_policy"]
                        target = model_artifact.get(
                            "model_selection_min_recall",
                            model_artifact["threshold_selection"]["min_recall"],
                        )
                    st.caption(
                        policy_text.format(target=target)
                    )
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    text["cv_model"]: name,
                                    text["candidate_precision"]: round(
                                        candidate.get("precision", float("nan")), 3
                                    ),
                                    text["candidate_recall"]: round(
                                        candidate.get("recall", float("nan")), 3
                                    ),
                                    text["candidate_threshold"]: round(
                                        candidate.get("threshold", float("nan")), 3
                                    ),
                                }
                                for name, candidate in model_artifact[
                                    "candidate_thresholds"
                                ].items()
                            ]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

                for title, metrics in (
                    (
                        text["default_metrics"],
                        model_artifact["test_metrics"],
                    ),
                    (
                        text["selected_metrics"],
                        model_artifact.get("threshold_test_metrics", {}),
                    ),
                ):
                    if metrics:
                        st.write(title)
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        text["metric_labels"][metric]: round(value, 3)
                                        for metric, value in metrics.items()
                                        if metric in text["metric_labels"]
                                    }
                                ]
                            ),
                            use_container_width=True,
                            hide_index=True,
                        )
    elif page == text["evaluation_page"]:
        st.warning(text["model_missing"])

    if page == text["feature_page"] and FEATURE_STUDY_PATH.is_file():
        feature_study = load_feature_study(
            str(FEATURE_STUDY_PATH), FEATURE_STUDY_PATH.stat().st_mtime
        )
        ranking = feature_study["ranking"]
        baseline_features = "Binary Morgan + six descriptors"
        baseline_result = next(
            row for row in ranking if row["candidate"] == baseline_features
        )
        winner = next(
            row
            for row in ranking
            if row["candidate"] == feature_study["selected_candidate"]
        )
        study_test = feature_study["selected_candidate_test_result"]

        st.header(text["feature_study_title"])
        st.write(text["feature_study_intro"])
        st.caption(text["feature_study_note"])
        with st.expander(text["feature_study_terms_title"]):
            st.markdown(text["feature_study_glossary"])
        with st.expander(text["feature_study_literature_title"]):
            st.markdown(text["feature_study_literature"])

        st.subheader(text["feature_study_winner"])
        winner_columns = st.columns(4)
        winner_columns[0].metric(
            text["feature_oof_recall"], f"{winner['oof_recall']:.2%}"
        )
        winner_columns[1].metric(
            text["feature_oof_precision"], f"{winner['oof_precision']:.2%}"
        )
        winner_columns[2].metric(
            text["feature_candidates_compared"], f"{len(ranking)}"
        )
        winner_columns[3].metric(
            text["feature_oof_missed"], f"{winner['oof_fn']:,}"
        )

        result_by_candidate = {
            result["candidate"]: result for result in ranking
        }
        descriptor_ablations = [
            "Without cLogP",
            "Without TPSA (A^2)",
            "Without Molecular weight (Da)",
            "Without Hydrogen-bond donors",
            "Without Hydrogen-bond acceptors",
            "Without Rotatable bonds",
        ]
        comparison_groups = [
            [
                baseline_features,
                *descriptor_ablations,
            ],
            [
                "Six descriptors only",
                "Binary Morgan only",
                baseline_features,
            ],
            [
                baseline_features,
                "Binary Morgan + six descriptors + three structural counts",
            ],
            [
                baseline_features,
                "Count Morgan + six descriptors",
            ],
        ]
        for section, candidate_names in zip(
            text["feature_study_sections"], comparison_groups
        ):
            section_results = [
                result_by_candidate[name]
                for name in candidate_names
                if name in result_by_candidate
            ]
            st.subheader(section["title"])
            st.write(section["compare"])
            chart_rows = [
                {
                    text["feature_candidate"]: text["feature_candidates"][
                        result["candidate"]
                    ],
                    text["feature_chart_precision"]: result["oof_precision"],
                }
                for result in section_results
            ]
            chart_data = pd.DataFrame(chart_rows).set_index(
                text["feature_candidate"]
            )
            st.bar_chart(
                chart_data,
                horizontal=True,
                x_label=text["feature_chart_x"],
                y_label=text["feature_chart_y"],
                height=max(220, len(section_results) * 55),
            )
            section_table = []
            for result in section_results:
                recall_range = result.get("fold_recall_range")
                section_table.append(
                    {
                        text["feature_candidate"]: text["feature_candidates"][
                            result["candidate"]
                        ],
                        text["feature_oof_precision"]: f"{result['oof_precision']:.2%}",
                        text["feature_oof_recall"]: f"{result['oof_recall']:.2%}",
                        text["feature_threshold"]: f"{result['decision_threshold']:.3f}",
                        text["feature_oof_missed"]: f"{result['oof_fn']:,}",
                        text["feature_fold_recall"]: (
                            f"{recall_range[0]:.1%}–{recall_range[1]:.1%}"
                            if recall_range
                            else "—"
                        ),
                    }
                )
            st.dataframe(
                pd.DataFrame(section_table),
                use_container_width=True,
                hide_index=True,
            )
            st.info(section["finding"])
        st.caption(text["feature_study_caveat"])

        st.subheader(text["feature_study_test"])
        test_columns = st.columns(2)
        test_columns[0].metric(
            text["metric_labels"]["precision"],
            f"{study_test['test_precision']:.2%}",
        )
        test_columns[1].metric(
            text["metric_labels"]["recall"],
            f"{study_test['test_recall']:.2%}",
        )

        if MODEL_PATH.is_file() and "threshold_test_metrics" in model_artifact:
            baseline_test = model_artifact["threshold_test_metrics"]
            baseline_confusion = model_artifact["threshold_test_confusion"]
            test_comparison = pd.DataFrame(
                [
                    {
                        text["feature_test_model"]: text["feature_baseline_name"],
                        text["metric_labels"]["precision"]: (
                            f"{baseline_test['precision']:.2%}"
                        ),
                        text["metric_labels"]["recall"]: (
                            f"{baseline_test['recall']:.2%}"
                        ),
                        text["feature_test_fp"]: (
                            f"{baseline_confusion['false_positives']:,}"
                        ),
                        text["feature_test_fn"]: (
                            f"{baseline_confusion['false_negatives']:,}"
                        ),
                    },
                    {
                        text["feature_test_model"]: text["feature_candidates"][
                            feature_study["selected_candidate"]
                        ],
                        text["metric_labels"]["precision"]: (
                            f"{study_test['test_precision']:.2%}"
                        ),
                        text["metric_labels"]["recall"]: (
                            f"{study_test['test_recall']:.2%}"
                        ),
                        text["feature_test_fp"]: f"{study_test['test_fp']:,}",
                        text["feature_test_fn"]: f"{study_test['test_fn']:,}",
                    },
                ]
            )
            st.dataframe(
                test_comparison,
                use_container_width=True,
                hide_index=True,
            )
            st.info(text["feature_study_test_caveat"])

        st.info(
            text["feature_study_takeaway"].format(
                candidate=text["feature_candidates"][winner["candidate"]],
                winner_precision=winner["oof_precision"],
                winner_recall=winner["oof_recall"],
                baseline_precision=baseline_result["oof_precision"],
                baseline_recall=baseline_result["oof_recall"],
                test_precision=study_test["test_precision"],
                test_recall=study_test["test_recall"],
            )
        )
    elif page == text["feature_page"] and MODEL_PATH.is_file():
        st.info(text["feature_study_missing"])


def render_molecule_page(text, compounds, model_artifact):
    st.header(text["molecule_page"])
    if compounds is None:
        st.warning(text["dataset_missing"])
    if model_artifact is None:
        st.warning(text["model_missing"])
    manual_entry = st.session_state.get("manual_smiles_mode", compounds is None)
    selected_compound = None
    if compounds is not None and not manual_entry:
        compound_options = compounds["smiles"].tolist()
        input_column, action_column = st.columns(
            [5, 1], vertical_alignment="bottom"
        )
        with input_column:
            selected_compound = st.selectbox(
                text["select_compound"],
                options=compound_options,
                index=None,
                placeholder=text["select_placeholder"],
                key="selected_compound",
            )
        with action_column:
            if st.button(
                text["enter_new"], key="enter_new", use_container_width=True
            ):
                st.session_state["manual_smiles_mode"] = True
                st.rerun()
        smiles = selected_compound or ""
    elif manual_entry:
        if compounds is not None:
            input_column, action_column = st.columns(
                [5, 1], vertical_alignment="bottom"
            )
            with input_column:
                smiles = st.text_input(
                    text["smiles_label"],
                    placeholder=text["placeholder"],
                    key="manual_smiles",
                )
            with action_column:
                if st.button(
                    text["choose_existing"],
                    key="choose_existing",
                    use_container_width=True,
                ):
                    st.session_state["manual_smiles_mode"] = False
                    st.rerun()
        else:
            smiles = st.text_input(
                text["smiles_label"],
                placeholder=text["placeholder"],
                key="manual_smiles",
            )

    submitted = st.button(text["submit"], key="submit_molecule")

    if compounds is not None:
        with st.expander(text["list_title"]):
            st.dataframe(
                compounds.rename(columns=text["table_columns"]),
                use_container_width=True,
                hide_index=True,
            )

    if submitted:
        molecule = parse_smiles(smiles)
        if molecule is None:
            st.error(text["invalid_smiles"])
        else:
            st.subheader(text["molecule"])
            st.image(Draw.MolToImage(molecule, size=(400, 300)))
            st.subheader(text["properties"])
            st.caption(text["properties_intro"])
            descriptors = calculate_descriptors(smiles)
            descriptor_rows = [
                {
                    text["property_label"]: text["descriptors"][name],
                    text["value_label"]: value,
                    text["meaning_label"]: text["descriptor_meanings"][name],
                }
                for name, value in descriptors.items()
            ]
            st.table(pd.DataFrame(descriptor_rows))
            if MODEL_PATH.is_file():
                fingerprint = molecular_features(
                    smiles,
                    radius=model_artifact["fingerprint_radius"],
                    n_bits=model_artifact["fingerprint_bits"],
                    include_descriptors=model_artifact.get("include_descriptors", False),
                )
                features = fingerprint.reshape(1, -1)
                score = float(inhibition_scores(model_artifact["model"], features)[0])
                prediction = (
                    int(score >= model_artifact["decision_threshold"])
                    if "decision_threshold" in model_artifact
                    else int(model_artifact["model"].predict(features)[0])
                )
                prediction_text = (
                    text["inhibitor"] if prediction == 1 else text["non_inhibitor"]
                )
                st.subheader(text["prediction"])
                st.metric(text["prediction"], prediction_text)
                st.metric(text["score"], f"{score:.1%}")
                if "decision_threshold" in model_artifact:
                    st.caption(text["threshold_summary"].format(threshold=model_artifact["decision_threshold"]))


page = st.radio(
    text["page_navigation"],
    (
        text["assessment_page"],
        text["evaluation_page"],
        text["feature_page"],
        text["molecule_page"],
    ),
    horizontal=True,
    label_visibility="collapsed",
    key="main_page",
)
st.title(text["title"])
model_artifact = (
    load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    if MODEL_PATH.is_file()
    else None
)
if page == text["assessment_page"]:
    st.header(page)
    if model_artifact is None or "decision_threshold" not in model_artifact:
        raise ValueError("The project review requires a trained model threshold.")
    render_assessment_content(text, model_artifact["decision_threshold"])
elif page in (text["evaluation_page"], text["feature_page"]):
    render_information_page(text, compounds, model_artifact, page)
else:
    render_molecule_page(text, compounds, model_artifact)