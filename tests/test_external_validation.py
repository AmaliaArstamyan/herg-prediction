import pandas as pd
import pytest

from src.external_validation import (
    _assay_strength_diagnostics,
    _classification_metrics,
    _prepare_external_data,
)


def test_external_cohorts_remove_exact_overlap_and_split_scaffolds():
    external = pd.DataFrame(
        {
            "ID": [1, 2, 3, 4, 5],
            "X": ["c1ccccc1", "Cc1ccccc1", "CCO", "CCCO", "CCO"],
            "hERG_at_10uM": [10, -60, 10, -60, 10],
            "hERG_inhib": [0, 1, 0, 1, 0],
        }
    )
    training = pd.DataFrame({"smiles": ["c1ccccc1"], "label": [0]})

    novel, scaffold_disjoint, audit = _prepare_external_data(external, training)

    assert audit["source_rows"] == 5
    assert audit["source_unique_structures"] == 4
    assert audit["duplicate_rows_removed"] == 1
    assert audit["exact_structure_overlap_rows_excluded"] == 1
    assert audit["exact_structure_overlap_matching_labels"] == 1
    assert audit["exact_structure_overlap_disagreeing_labels"] == 0
    assert audit["exact_structure_overlap_label_agreement"] == 1
    assert audit["external_scaffold_overlap_rows"] == 1
    assert len(novel) == 3
    assert len(scaffold_disjoint) == 2
    assert set(scaffold_disjoint["X"]) == {"CCO", "CCCO"}


def test_external_labels_must_match_documented_activity_rule():
    external = pd.DataFrame(
        {
            "ID": [1],
            "X": ["CCO"],
            "hERG_at_10uM": [-60],
            "hERG_inhib": [0],
        }
    )
    training = pd.DataFrame({"smiles": ["c1ccccc1"], "label": [0]})

    with pytest.raises(ValueError, match="TDC labels disagree"):
        _prepare_external_data(external, training)


def test_metrics_apply_the_frozen_threshold_and_report_confusion():
    metrics = _classification_metrics(
        labels=[1, 1, 0, 0],
        scores=[0.8, 0.6, 0.7, 0.2],
        threshold=0.65,
    )

    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["confusion"] == {
        "true_negatives": 1,
        "false_positives": 1,
        "false_negatives": 1,
        "true_positives": 1,
    }


def test_assay_strength_diagnostics_separate_capture_and_false_alarm_rates():
    rows = pd.DataFrame(
        {
            "label": [1, 1, 1, 0, 0, 0],
            "hERG_at_10uM": [-90, -70, -55, -45, -30, 10],
        }
    )
    diagnostics = _assay_strength_diagnostics(
        rows,
        scores=[0.8, 0.6, 0.3, 0.7, 0.4, 0.2],
        threshold=0.642487,
    )

    by_band = {item["assay_band"]: item for item in diagnostics}
    assert (
        by_band["<= -80 (positive; most negative band)"]["positive_capture_rate"]
        == 1
    )
    assert by_band["(-80, -60] (positive)"]["positive_capture_rate"] == 0
    assert (
        by_band["(-60, -50) (positive; near cutoff)"]["positive_capture_rate"]
        == 0
    )
    assert (
        by_band["[-50, -40) (negative; near cutoff)"]["negative_false_positive_rate"]
        == 1
    )
    assert by_band["[-40, 0) (negative)"]["negative_false_positive_rate"] == 0