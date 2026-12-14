"""Evaluate the frozen Karim hERG model on external TDC hERG Central data."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.molecules import (
    molecular_features_from_molecule,
    parse_smiles,
    scaffold_key,
)
from src.modeling import inhibition_scores

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXTERNAL_PATH = ROOT / "data/raw/downloaded/herg_central.tab"
DEFAULT_TRAINING_PATH = ROOT / "data/raw/herg_karim.csv"
DEFAULT_MODEL_PATH = ROOT / "models/herg_model.joblib"
DEFAULT_OUTPUT_PATH = ROOT / "data/processed/external_validation_herg_central.json"
BOOTSTRAP_REPLICATES = 500
BOOTSTRAP_SEED = 42


def _file_sha256(path):
    digest = sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _classification_metrics(labels, scores, threshold):
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=float)
    if len(labels) != len(scores) or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Expected equally sized labels containing both binary classes.")
    if not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Expected finite model scores between zero and one.")
    predictions = (scores >= threshold).astype(np.int8)
    return {
        "n": int(len(labels)),
        "positives": int(labels.sum()),
        "negatives": int(len(labels) - labels.sum()),
        "prevalence": float(labels.mean()),
        "threshold": float(threshold),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "confusion": {
            "true_negatives": int(np.sum((labels == 0) & (predictions == 0))),
            "false_positives": int(np.sum((labels == 0) & (predictions == 1))),
            "false_negatives": int(np.sum((labels == 1) & (predictions == 0))),
            "true_positives": int(np.sum((labels == 1) & (predictions == 1))),
        },
    }


def _assay_strength_diagnostics(rows, scores, threshold):
    """Describe errors by the source assay signal without changing the cutoff."""
    diagnostics = rows.loc[:, ["label", "hERG_at_10uM"]].copy()
    diagnostics["score"] = np.asarray(scores, dtype=float)
    diagnostics["predicted_positive"] = (
        diagnostics["score"] >= threshold
    ).astype(np.int8)
    bins = [-np.inf, -80, -60, -50, -40, 0, np.inf]
    labels = [
        "<= -80 (positive; most negative band)",
        "(-80, -60] (positive)",
        "(-60, -50) (positive; near cutoff)",
        "[-50, -40) (negative; near cutoff)",
        "[-40, 0) (negative)",
        ">= 0 (negative)",
    ]
    diagnostics["assay_band"] = pd.cut(
        diagnostics["hERG_at_10uM"],
        bins=bins,
        labels=labels,
        right=True,
        include_lowest=True,
    )
    result = []
    for band, group in diagnostics.groupby("assay_band", observed=True):
        labels_in_band = group["label"].to_numpy()
        predictions = group["predicted_positive"].to_numpy()
        true_positive_count = int(np.sum((labels_in_band == 1) & (predictions == 1)))
        positive_count = int(np.sum(labels_in_band == 1))
        negative_count = int(np.sum(labels_in_band == 0))
        false_positive_count = int(
            np.sum((labels_in_band == 0) & (predictions == 1))
        )
        result.append(
            {
                "assay_band": str(band),
                "n": int(len(group)),
                "positives": positive_count,
                "negatives": negative_count,
                "predicted_positive": int(predictions.sum()),
                "mean_model_score": float(group["score"].mean()),
                "positive_capture_rate": (
                    true_positive_count / positive_count if positive_count else None
                ),
                "negative_false_positive_rate": (
                    false_positive_count / negative_count if negative_count else None
                ),
            }
        )
    return result


def _clustered_confidence_intervals(
    labels,
    scores,
    scaffolds,
    threshold,
    replicates=BOOTSTRAP_REPLICATES,
    seed=BOOTSTRAP_SEED,
):
    """Bootstrap scaffold groups, not individual molecules, at a frozen threshold."""
    labels = np.asarray(labels, dtype=np.int8)
    predictions = (np.asarray(scores) >= threshold).astype(np.int8)
    scaffold_codes, unique_scaffolds = pd.factorize(scaffolds, sort=False)
    group_count = len(unique_scaffolds)
    if group_count < 2:
        raise ValueError("At least two scaffold groups are required for bootstrap intervals.")

    group_statistics = np.column_stack(
        [
            np.bincount(
                scaffold_codes,
                weights=values.astype(float),
                minlength=group_count,
            )
            for values in (
                (predictions == 1) & (labels == 1),
                (predictions == 1) & (labels == 0),
                (predictions == 0) & (labels == 1),
            )
        ]
    )
    rng = np.random.default_rng(seed)
    precision_values = np.empty(replicates)
    recall_values = np.empty(replicates)
    for index in range(replicates):
        sampled_groups = rng.integers(0, group_count, size=group_count)
        true_positive, false_positive, false_negative = (
            group_statistics[sampled_groups].sum(axis=0)
        )
        precision_values[index] = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0
        )
        recall_values[index] = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0
        )
    return {
        "precision_95_ci": np.quantile(precision_values, [0.025, 0.975]).tolist(),
        "recall_95_ci": np.quantile(recall_values, [0.025, 0.975]).tolist(),
        "method": "95% percentile bootstrap, resampling Murcko scaffold groups",
        "replicates": int(replicates),
        "seed": int(seed),
        "scaffold_groups": int(group_count),
    }


def _prepare_external_data(external, training):
    required_external = {"ID", "X", "hERG_at_10uM", "hERG_inhib"}
    required_training = {"smiles", "label"}
    if not required_external.issubset(external.columns):
        missing = sorted(required_external - set(external.columns))
        raise ValueError(f"External data is missing columns: {missing}")
    if not required_training.issubset(training.columns):
        missing = sorted(required_training - set(training.columns))
        raise ValueError(f"Training data is missing columns: {missing}")
    if external[list(required_external)].isna().any().any():
        raise ValueError("External source contains missing required values.")
    if not set(external["hERG_inhib"].unique()).issubset({0, 1}):
        raise ValueError("External hERG_inhib labels must be binary 0/1.")

    labels = external["hERG_inhib"].astype(np.int8)
    derived_labels = (external["hERG_at_10uM"] < -50).astype(np.int8)
    if not np.array_equal(derived_labels.to_numpy(), labels.to_numpy()):
        raise ValueError("TDC labels disagree with hERG_at_10uM < -50.")

    canonical_smiles = []
    scaffolds = []
    invalid_rows = []
    for row_index, smiles in enumerate(external["X"].astype(str)):
        molecule = parse_smiles(smiles)
        if molecule is None:
            invalid_rows.append(row_index)
            canonical_smiles.append(None)
            scaffolds.append(None)
            continue
        canonical_smiles.append(Chem.MolToSmiles(molecule, canonical=True))
        scaffold = MurckoScaffold.GetScaffoldForMol(molecule)
        scaffold_smiles = Chem.MolToSmiles(scaffold, canonical=True)
        scaffolds.append(
            scaffold_smiles or f"acyclic:{Chem.MolToSmiles(molecule, canonical=True)}"
        )

    prepared = external.copy()
    prepared["label"] = labels.to_numpy()
    prepared["canonical_smiles"] = canonical_smiles
    prepared["scaffold"] = scaffolds
    if invalid_rows:
        prepared = prepared.drop(prepared.index[invalid_rows])
    unique_structure_count = int(prepared["canonical_smiles"].nunique())

    duplicate_structures = prepared.duplicated("canonical_smiles", keep=False)
    conflicting_structures = (
        prepared.loc[duplicate_structures]
        .groupby("canonical_smiles")["label"]
        .nunique()
        .loc[lambda values: values > 1]
        .index
    )
    conflicting_rows = int(
        prepared["canonical_smiles"].isin(conflicting_structures).sum()
    )
    prepared = prepared.loc[
        ~prepared["canonical_smiles"].isin(conflicting_structures)
    ].drop_duplicates("canonical_smiles", keep="first")

    training_labels_by_structure = {}
    training_scaffolds = set()
    for smiles, label in training[["smiles", "label"]].itertuples(
        index=False, name=None
    ):
        smiles = str(smiles)
        molecule = parse_smiles(smiles)
        if molecule is None:
            raise ValueError("Training data contains an invalid SMILES.")
        canonical = Chem.MolToSmiles(molecule, canonical=True)
        training_label = int(label)
        previous_label = training_labels_by_structure.setdefault(
            canonical, training_label
        )
        if previous_label != training_label:
            raise ValueError(
                "Training data contains conflicting labels for one canonical structure."
            )
        training_scaffolds.add(scaffold_key(smiles))

    exact_overlap = prepared["canonical_smiles"].isin(training_labels_by_structure)
    overlap_rows = prepared.loc[exact_overlap, ["canonical_smiles", "label"]].copy()
    overlap_rows["training_label"] = overlap_rows["canonical_smiles"].map(
        training_labels_by_structure
    )
    matching_overlap = overlap_rows["label"].eq(overlap_rows["training_label"])
    training_positive_external_negative = int(
        ((overlap_rows["training_label"] == 1) & (overlap_rows["label"] == 0)).sum()
    )
    training_negative_external_positive = int(
        ((overlap_rows["training_label"] == 0) & (overlap_rows["label"] == 1)).sum()
    )
    external_novel = prepared.loc[~exact_overlap].copy()
    scaffold_disjoint = external_novel.loc[
        ~external_novel["scaffold"].isin(training_scaffolds)
    ].copy()

    audit = {
        "source_rows": int(len(external)),
        "source_positive": int(labels.sum()),
        "source_negative": int(len(labels) - labels.sum()),
        "source_unique_structures": unique_structure_count,
        "invalid_smiles": int(len(invalid_rows)),
        "conflicting_duplicate_structures": int(len(conflicting_structures)),
        "conflicting_duplicate_rows_excluded": conflicting_rows,
        "duplicate_rows_removed": int(
            len(external) - len(invalid_rows) - conflicting_rows - len(prepared)
        ),
        "exact_structure_overlap_rows_excluded": int(exact_overlap.sum()),
        "exact_structure_overlap_positive": int(
            prepared.loc[exact_overlap, "label"].sum()
        ),
        "exact_structure_overlap_label_comparisons": int(len(overlap_rows)),
        "exact_structure_overlap_matching_labels": int(matching_overlap.sum()),
        "exact_structure_overlap_disagreeing_labels": int((~matching_overlap).sum()),
        "exact_structure_overlap_label_agreement": (
            float(matching_overlap.mean()) if len(overlap_rows) else None
        ),
        "training_positive_external_negative": training_positive_external_negative,
        "training_negative_external_positive": training_negative_external_positive,
        "external_unique_rows": int(len(external_novel)),
        "external_unique_positive": int(external_novel["label"].sum()),
        "external_unique_negative": int(
            len(external_novel) - external_novel["label"].sum()
        ),
        "external_scaffold_overlap_rows": int(
            external_novel["scaffold"].isin(training_scaffolds).sum()
        ),
        "external_scaffold_overlap_groups": int(
            external_novel.loc[
                external_novel["scaffold"].isin(training_scaffolds), "scaffold"
            ].nunique()
        ),
        "external_scaffold_disjoint_rows": int(len(scaffold_disjoint)),
        "external_scaffold_disjoint_positive": int(scaffold_disjoint["label"].sum()),
        "external_scaffold_disjoint_negative": int(
            len(scaffold_disjoint) - scaffold_disjoint["label"].sum()
        ),
    }
    return external_novel, scaffold_disjoint, audit


def _score_rows(
    model, rows, radius, bits, include_descriptors, batch_size, progress=None
):
    scores = np.empty(len(rows), dtype=float)
    for start in range(0, len(rows), batch_size):
        stop = min(start + batch_size, len(rows))
        features = np.vstack(
            [
                molecular_features_from_molecule(
                    parse_smiles(smiles),
                    radius=radius,
                    n_bits=bits,
                    include_descriptors=include_descriptors,
                )
                for smiles in rows["X"].iloc[start:stop]
            ]
        )
        scores[start:stop] = inhibition_scores(model, features)
        if progress is not None and (
            stop == len(rows) or stop // batch_size != start // batch_size
        ):
            progress(stop, len(rows))
    return scores


def run_external_validation(
    external_path=DEFAULT_EXTERNAL_PATH,
    training_path=DEFAULT_TRAINING_PATH,
    model_path=DEFAULT_MODEL_PATH,
    output_path=DEFAULT_OUTPUT_PATH,
    batch_size=8192,
):
    external_path = Path(external_path)
    training_path = Path(training_path)
    model_path = Path(model_path)
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    for path in (external_path, training_path, model_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required validation input not found: {path}")

    artifact = joblib.load(model_path)
    training_hash = _file_sha256(training_path)
    if artifact.get("dataset_sha256") != training_hash:
        raise ValueError("Training data hash differs from the saved model artifact.")
    threshold_selection = artifact.get("threshold_selection", {})
    if threshold_selection.get("source") != "training_scaffold_oof":
        raise ValueError("Saved threshold is not documented as training-OOF selected.")
    external_hash = _file_sha256(external_path)
    print("Reading and auditing external structures...", flush=True)
    external = pd.read_csv(external_path, sep="\t")
    training = pd.read_csv(training_path)
    external_novel, scaffold_disjoint, audit = _prepare_external_data(
        external, training
    )
    print(
        f"Scoring {len(external_novel):,} exact-structure-novel molecules "
        f"at the saved threshold {artifact['decision_threshold']:.6f}...",
        flush=True,
    )

    scores = _score_rows(
        artifact["model"],
        external_novel,
        int(artifact["fingerprint_radius"]),
        int(artifact["fingerprint_bits"]),
        bool(artifact["include_descriptors"]),
        batch_size,
        progress=lambda done, total: print(
            f"  scored {done:,}/{total:,}", flush=True
        ),
    )
    external_novel["score"] = scores
    novel_scores = external_novel["score"]
    disjoint_scores = external_novel.loc[scaffold_disjoint.index, "score"]
    threshold = float(artifact["decision_threshold"])

    def cohort_result(rows, cohort_scores):
        result = _classification_metrics(rows["label"], cohort_scores, threshold)
        result["clustered_confidence_intervals"] = _clustered_confidence_intervals(
            rows["label"], cohort_scores, rows["scaffold"], threshold
        )
        return result

    report = {
        "dataset_name": "TDC hERG Central",
        "dataset_source": "https://tdcommons.ai/single_pred_tasks/tox/",
        "dataset_citation": (
            "Du et al. hERGCentral: a large database to store, retrieve, and "
            "analyze compound-human hERG channel interactions. "
            "Assay Drug Dev Technol. 2011."
        ),
        "label_rule": "hERG_inhib = 1 exactly when hERG_at_10uM < -50 (TDC documentation)",
        "threshold_policy": (
            "The saved Karim-model threshold is applied unchanged; no threshold "
            "selection or model fitting uses external labels."
        ),
        "evaluation_status": "post_hoc_recalculation_on_previously_inspected_cohort",
        "evaluation_note": (
            "This external cohort was inspected during an earlier evaluation; "
            "updated-threshold results are not fresh independent confirmation."
        ),
        "model_name": artifact["model_name"],
        "decision_threshold": threshold,
        "external_sha256": external_hash,
        "training_sha256": training_hash,
        "model_sha256": _file_sha256(model_path),
        "audit": audit,
        "exact_structure_novel": cohort_result(external_novel, novel_scores),
        "scaffold_disjoint": cohort_result(scaffold_disjoint, disjoint_scores),
        "scaffold_disjoint_assay_strength": _assay_strength_diagnostics(
            scaffold_disjoint, disjoint_scores, threshold
        ),
        "limitations": [
            "TDC reports the hERG Central dataset license as unspecified.",
            "The external cohort is strongly class-imbalanced; precision depends on prevalence.",
            "Exact-structure overlap was removed; scaffold-disjoint results are reported separately.",
            "Confidence intervals are scaffold-cluster bootstrap intervals for precision and recall only.",
            "Activity labels and assays may not match the Karim training set exactly.",
        ],
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the frozen Karim model on external TDC hERG Central data."
    )
    parser.add_argument("--external", type=Path, default=DEFAULT_EXTERNAL_PATH)
    parser.add_argument("--training", type=Path, default=DEFAULT_TRAINING_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--batch-size", type=int, default=8192)
    args = parser.parse_args()
    report = run_external_validation(
        args.external,
        args.training,
        args.model,
        args.output,
        args.batch_size,
    )
    print(f"External source rows: {report['audit']['source_rows']}")
    print(f"Exact-structure novel rows: {report['exact_structure_novel']['n']}")
    print(f"Scaffold-disjoint rows: {report['scaffold_disjoint']['n']}")
    for name in ("exact_structure_novel", "scaffold_disjoint"):
        result = report[name]
        print(
            f"{name}: prevalence={result['prevalence']:.4%}, "
            f"precision={result['precision']:.4%}, recall={result['recall']:.4%}, "
            f"AP={result['average_precision']:.4f}, ROC-AUC={result['roc_auc']:.4f}"
        )
        print(f"  confusion={result['confusion']}")
        print(f"  clustered 95% CIs={result['clustered_confidence_intervals']}")
    print("Scaffold-disjoint results by source assay-strength band:")
    for band in report["scaffold_disjoint_assay_strength"]:
        capture = band["positive_capture_rate"]
        false_positive_rate = band["negative_false_positive_rate"]
        if capture is not None:
            rate_summary = f"positive_capture_rate={capture:.3%}"
        else:
            rate_summary = (
                f"negative_false_positive_rate={false_positive_rate:.3%}"
            )
        print(f"  {band['assay_band']}: n={band['n']}, {rate_summary}")
    print(f"Saved report: {args.output}")


if __name__ == "__main__":
    main()