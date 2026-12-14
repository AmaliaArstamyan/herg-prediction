"""Reproduce the scaffold-CV feature study for hERG inhibition prediction."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.molecules import (
    additional_structural_descriptors,
    calculate_descriptors,
    morgan_count_fingerprint,
    morgan_fingerprint,
)
from src.modeling import select_recall_threshold

DESCRIPTOR_NAMES = (
    "Molecular weight (Da)",
    "cLogP",
    "TPSA (A^2)",
    "Hydrogen-bond donors",
    "Hydrogen-bond acceptors",
    "Rotatable bonds",
)
STRUCTURAL_DESCRIPTOR_NAMES = (
    "Ring count",
    "Aromatic ring count",
    "Nitrogen atom count",
)
BASE_FEATURE_SET = "Binary Morgan + six descriptors"


def _candidate_features(binary, counts, descriptors, structural):
    yield BASE_FEATURE_SET, np.hstack((binary, descriptors))
    for index, name in enumerate(DESCRIPTOR_NAMES):
        remaining = np.delete(descriptors, index, axis=1)
        yield f"Without {name}", np.hstack((binary, remaining))
    yield "Binary Morgan only", binary
    yield "Six descriptors only", descriptors
    yield (
        "Binary Morgan + six descriptors + three structural counts",
        np.hstack((binary, descriptors, structural)),
    )
    yield "Count Morgan + six descriptors", np.hstack((counts, descriptors))


def _forest(random_state: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        class_weight="balanced_subsample",
        n_estimators=600,
        n_jobs=-1,
        random_state=random_state,
    )


def run_feature_study(
    csv_path: str | Path,
    artifact_path: str | Path,
    output_path: str | Path,
    min_recall: float = 0.90,
    reuse_oof: bool = False,
) -> dict:
    csv_path = Path(csv_path)
    artifact_path = Path(artifact_path)
    output_path = Path(output_path)
    dataset_hash = sha256(csv_path.read_bytes()).hexdigest()
    artifact = joblib.load(artifact_path)
    if dataset_hash != artifact.get("dataset_sha256"):
        raise ValueError(
            "Dataset does not match the saved model artifact; "
            "feature experiments must use its original split."
        )
    if artifact.get("model_name") != "RF descriptors (600 trees)":
        raise ValueError(
            "This study requires the saved 600-tree descriptor Random Forest "
            "artifact so its OOF folds and baseline scores are available."
        )
    if not 0 < min_recall <= 1:
        raise ValueError("min_recall must be in (0, 1].")

    dataset = pd.read_csv(csv_path)
    labels = pd.to_numeric(dataset["label"], errors="raise").to_numpy(
        dtype=np.int8
    )
    smiles_values = dataset["smiles"].astype(str).tolist()
    train_indices = np.asarray(artifact["train_indices"], dtype=int)
    test_indices = artifact["test_predictions"]["row_index"].to_numpy(
        dtype=int
    )
    oof = artifact["oof_predictions"].sort_values("row_index")
    fold_by_row = dict(
        zip(oof["row_index"].astype(int), oof["fold"].astype(int))
    )
    folds = sorted(set(fold_by_row.values()))
    if (
        set(train_indices) != set(fold_by_row)
        or set(train_indices).intersection(test_indices)
        or len(train_indices) + len(test_indices) != len(dataset)
    ):
        raise ValueError("Saved train, OOF, and test split metadata is inconsistent.")
    if not set(oof["scaffold"]).isdisjoint(
        artifact["test_predictions"]["scaffold"]
    ):
        raise ValueError("A scaffold appears in both OOF training and held-out test.")

    binary_rows = []
    count_rows = []
    descriptor_rows = []
    structural_rows = []
    for index, smiles in enumerate(smiles_values, start=1):
        binary_rows.append(
            morgan_fingerprint(
                smiles,
                radius=artifact["fingerprint_radius"],
                n_bits=artifact["fingerprint_bits"],
            )
        )
        count_rows.append(
            morgan_count_fingerprint(
                smiles,
                radius=artifact["fingerprint_radius"],
                n_bits=artifact["fingerprint_bits"],
            )
        )
        descriptor_rows.append(list(calculate_descriptors(smiles).values()))
        structural_rows.append(
            list(additional_structural_descriptors(smiles).values())
        )
        if index % 2000 == 0:
            print(f"Prepared features for {index:,}/{len(smiles_values):,} compounds", flush=True)

    binary = np.vstack(binary_rows)
    counts = np.vstack(count_rows)
    descriptors = np.asarray(descriptor_rows, dtype=np.float32)
    structural = np.asarray(structural_rows, dtype=np.float32)
    del binary_rows, count_rows, descriptor_rows, structural_rows

    fold_masks = {
        fold: np.asarray(
            [fold_by_row[int(row_index)] == fold for row_index in train_indices]
        )
        for fold in folds
    }
    oof_output = output_path.with_name(f"{output_path.stem}_oof.csv")
    saved_oof = None
    if reuse_oof:
        if not oof_output.is_file():
            raise FileNotFoundError(
                f"Saved OOF scores are required for reuse: {oof_output}"
            )
        saved_oof = pd.read_csv(oof_output)
        required_columns = {"candidate", "row_index", "label", "fold", "score"}
        if not required_columns.issubset(saved_oof.columns):
            raise ValueError("Saved feature-study OOF file has an invalid schema.")
        expected_candidates = {
            name
            for name, _ in _candidate_features(
                binary, counts, descriptors, structural
            )
        }
        if set(saved_oof["candidate"]) != expected_candidates:
            raise ValueError(
                "Saved feature-study OOF candidates do not match this study."
            )
        if saved_oof.duplicated(["candidate", "row_index"]).any():
            raise ValueError("Saved feature-study OOF rows contain duplicates.")

    oof_records = []
    summaries = []
    for candidate_name, features in _candidate_features(
        binary, counts, descriptors, structural
    ):
        print(f"Evaluating {candidate_name}", flush=True)
        if saved_oof is not None:
            candidate_oof = (
                saved_oof.loc[saved_oof["candidate"] == candidate_name]
                .set_index("row_index")
            )
            if set(candidate_oof.index.astype(int)) != set(train_indices):
                raise ValueError(
                    f"Saved OOF rows are incomplete for {candidate_name}."
                )
            candidate_oof = candidate_oof.loc[train_indices]
            expected_labels = labels[train_indices]
            expected_folds = np.asarray(
                [fold_by_row[int(index)] for index in train_indices]
            )
            if (
                not np.array_equal(
                    candidate_oof["label"].to_numpy(dtype=np.int8),
                    expected_labels,
                )
                or not np.array_equal(
                    candidate_oof["fold"].to_numpy(dtype=int),
                    expected_folds,
                )
            ):
                raise ValueError(
                    f"Saved OOF labels or folds do not match for {candidate_name}."
                )
            oof_scores = candidate_oof["score"].to_numpy(dtype=float)
        elif candidate_name == BASE_FEATURE_SET:
            score_by_row = dict(
                zip(
                    artifact["oof_predictions"]["row_index"].astype(int),
                    artifact["oof_predictions"]["score"].astype(float),
                )
            )
            oof_scores = np.asarray(
                [score_by_row[int(index)] for index in train_indices]
            )
        else:
            oof_scores = np.full(len(train_indices), np.nan, dtype=float)
            for fold_number, fold in enumerate(folds, start=1):
                validation_mask = fold_masks[fold]
                fold_train_indices = train_indices[~validation_mask]
                fold_validation_indices = train_indices[validation_mask]
                model = _forest(artifact["random_state"])
                model.fit(features[fold_train_indices], labels[fold_train_indices])
                oof_scores[validation_mask] = model.predict_proba(
                    features[fold_validation_indices]
                )[:, 1]
                print(
                    f"  scaffold fold {fold_number}/{len(folds)} complete",
                    flush=True,
                )
        if not np.isfinite(oof_scores).all():
            raise RuntimeError(f"OOF scores are incomplete for {candidate_name}.")

        try:
            selection = select_recall_threshold(
                labels[train_indices], oof_scores, min_recall=min_recall
            )
        except ValueError as error:
            if "No training OOF threshold reaches recall" not in str(error):
                raise
            selection = None

        fold_average_precision = []
        fold_precision = []
        fold_recall = []
        for fold in folds:
            mask = fold_masks[fold]
            fold_labels = labels[train_indices][mask]
            fold_scores = oof_scores[mask]
            fold_average_precision.append(
                float(average_precision_score(fold_labels, fold_scores))
            )
            if selection:
                fold_predictions = (
                    fold_scores >= selection["threshold"]
                ).astype(np.int8)
                fold_precision.append(
                    float(
                        precision_score(
                            fold_labels, fold_predictions, zero_division=0
                        )
                    )
                )
                fold_recall.append(
                    float(
                        recall_score(
                            fold_labels, fold_predictions, zero_division=0
                        )
                    )
                )
        summary = {
            "candidate": candidate_name,
            "feature_count": int(features.shape[1]),
            "oof_precision": selection["precision"] if selection else None,
            "oof_recall": selection["recall"] if selection else None,
            "decision_threshold": selection["threshold"] if selection else None,
            "mean_fold_average_precision": float(np.mean(fold_average_precision)),
            "fold_average_precision": fold_average_precision,
            "fold_precision_at_pooled_oof_threshold": fold_precision,
            "fold_recall_at_pooled_oof_threshold": fold_recall,
            "fold_precision_range": (
                [min(fold_precision), max(fold_precision)]
                if fold_precision
                else None
            ),
            "fold_recall_range": (
                [min(fold_recall), max(fold_recall)] if fold_recall else None
            ),
            "oof_tp": (
                int(
                    np.sum(
                        (labels[train_indices] == 1)
                        & (oof_scores >= selection["threshold"])
                    )
                )
                if selection
                else None
            ),
            "oof_fn": (
                int(
                    np.sum(
                        (labels[train_indices] == 1)
                        & (oof_scores < selection["threshold"])
                    )
                )
                if selection
                else None
            ),
            "meets_oof_recall_target": selection is not None,
        }
        summaries.append(summary)
        oof_records.extend(
            {
                "candidate": candidate_name,
                "row_index": int(row_index),
                "label": int(labels[row_index]),
                "fold": int(fold_by_row[int(row_index)]),
                "score": float(score),
            }
            for row_index, score in zip(train_indices, oof_scores)
        )
        del features

    feasible = [row for row in summaries if row["meets_oof_recall_target"]]
    if not feasible:
        raise ValueError(
            f"No feature configuration reached {min_recall:.0%} OOF recall."
        )
    ranked = sorted(
        feasible,
        key=lambda row: (
            row["oof_precision"],
            row["mean_fold_average_precision"],
            row["oof_recall"],
            row["candidate"],
        ),
        reverse=True,
    )
    for rank, summary in enumerate(ranked, start=1):
        summary["oof_rank"] = rank
    winner = ranked[0]

    selected_features = next(
        features
        for name, features in _candidate_features(
            binary, counts, descriptors, structural
        )
        if name == winner["candidate"]
    )
    final_model = _forest(artifact["random_state"])
    final_model.fit(selected_features[train_indices], labels[train_indices])
    test_scores = final_model.predict_proba(selected_features[test_indices])[:, 1]
    test_predictions = (
        test_scores >= winner["decision_threshold"]
    ).astype(np.int8)
    test_labels = labels[test_indices]
    test_summary = {
        "test_average_precision": float(
            average_precision_score(test_labels, test_scores)
        ),
        "test_roc_auc": float(roc_auc_score(test_labels, test_scores)),
        "test_precision": float(
            precision_score(test_labels, test_predictions, zero_division=0)
        ),
        "test_recall": float(
            np.sum((test_labels == 1) & (test_predictions == 1))
            / max(1, np.sum(test_labels == 1))
        ),
        "test_tp": int(np.sum((test_labels == 1) & (test_predictions == 1))),
        "test_fn": int(np.sum((test_labels == 1) & (test_predictions == 0))),
        "test_fp": int(np.sum((test_labels == 0) & (test_predictions == 1))),
        "test_tn": int(np.sum((test_labels == 0) & (test_predictions == 0))),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not reuse_oof:
        pd.DataFrame(oof_records).to_csv(oof_output, index=False)
    result = {
        "protocol": {
            "dataset_sha256": dataset_hash,
            "train_size": len(train_indices),
            "test_size": len(test_indices),
            "scaffold_cv_folds": len(folds),
            "minimum_oof_recall": min_recall,
            "model": "Random Forest, 600 trees, balanced_subsample class weights",
            "fingerprint_radius": artifact["fingerprint_radius"],
            "fingerprint_bits": artifact["fingerprint_bits"],
            "selection": (
                "For each feature configuration, select the threshold on "
                "pooled training OOF scores to maximize precision subject to "
                f"recall >= {min_recall:.0%}. Rank by pooled OOF precision, "
                "then mean fold Average Precision, then recall. Fold-level "
                "precision and recall at the pooled threshold are reported "
                "to show variability; the pooled recall target is not "
                "guaranteed in each fold or for future compounds."
            ),
            "oof_scores_reused": reuse_oof,
            "test_policy": (
                "Evaluate the OOF-selected configuration once on the saved "
                "held-out test partition. Prior project experiments have used "
                "this test partition, so test results are descriptive rather "
                "than a new independent validation."
            ),
        },
        "ranking": ranked,
        "infeasible_candidates": [
            row for row in summaries if not row["meets_oof_recall_target"]
        ],
        "selected_candidate": winner["candidate"],
        "selected_candidate_test_result": test_summary,
        "oof_predictions_file": oof_output.name,
    }
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nTraining-only OOF ranking:", flush=True)
    print(
        pd.DataFrame(ranked)[
            [
                "oof_rank",
                "candidate",
                "oof_precision",
                "oof_recall",
                "decision_threshold",
                "mean_fold_average_precision",
                "oof_fn",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print("\nOOF-selected candidate test result:", flush=True)
    print(json.dumps(test_summary, ensure_ascii=False, indent=2), flush=True)
    print(f"\nSaved report to {output_path}", flush=True)
    print(f"Saved OOF scores to {oof_output}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="data/raw/herg_karim.csv")
    parser.add_argument("--artifact", default="models/herg_model.joblib")
    parser.add_argument("--output", default="data/processed/feature_study.json")
    parser.add_argument("--min-recall", type=float, default=0.90)
    parser.add_argument(
        "--reuse-oof",
        action="store_true",
        help="Reuse saved OOF scores and reselect thresholds without rerunning CV.",
    )
    args = parser.parse_args()
    run_feature_study(
        args.csv, args.artifact, args.output, args.min_recall, args.reuse_oof
    )


if __name__ == "__main__":
    main()
