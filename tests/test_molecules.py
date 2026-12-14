import pytest

from src.molecules import (
    additional_structural_descriptors,
    calculate_descriptors,
    morgan_count_fingerprint,
    morgan_fingerprint,
    molecular_features,
    molecular_features_from_molecule,
    parse_smiles,
    scaffold_key,
)


def test_parse_smiles_accepts_valid_molecule():
    molecule = parse_smiles("CCO")

    assert molecule is not None


@pytest.mark.parametrize("smiles", ["", "not-a-smiles"])
def test_calculate_descriptors_rejects_invalid_smiles(smiles):
    with pytest.raises(ValueError, match="Invalid SMILES"):
        calculate_descriptors(smiles)


def test_calculate_descriptors_returns_expected_properties():
    descriptors = calculate_descriptors("CCO")

    assert descriptors["Molecular weight (Da)"] == pytest.approx(46.07)
    assert descriptors["Hydrogen-bond donors"] == 1


def test_morgan_fingerprint_has_requested_size():
    fingerprint = morgan_fingerprint("CCO", n_bits=128)

    assert fingerprint.shape == (128,)
    assert set(fingerprint).issubset({0, 1})


def test_morgan_count_fingerprint_preserves_repeated_feature_counts():
    counts = morgan_count_fingerprint("CC(C)C", n_bits=128)
    binary = morgan_fingerprint("CC(C)C", n_bits=128)

    assert counts.shape == (128,)
    assert counts.dtype.kind in "iu"
    assert set(binary).issubset({0, 1})
    assert counts.max() > 1
    assert (counts > 0).sum() == binary.sum()
    assert counts.sum() > binary.sum()


def test_additional_structural_descriptors_count_rings_and_nitrogen():
    descriptors = additional_structural_descriptors("n1ccccc1N")

    assert descriptors == {
        "Ring count": 1,
        "Aromatic ring count": 1,
        "Nitrogen atom count": 2,
    }


def test_scaffold_key_groups_molecules_with_the_same_ring_scaffold():
    assert scaffold_key("c1ccccc1") == scaffold_key("Cc1ccccc1")


def test_descriptor_features_preserve_fingerprint_and_descriptor_order():
    import numpy as np
    features = molecular_features("CCO", n_bits=128, include_descriptors=True)
    assert features.shape == (134,)
    np.testing.assert_array_equal(features[:128], morgan_fingerprint("CCO", n_bits=128))
    np.testing.assert_allclose(features[128:], list(calculate_descriptors("CCO").values()))


def test_preparsed_molecule_features_match_smiles_features():
    import numpy as np

    smiles_features = molecular_features(
        "CCO", n_bits=128, include_descriptors=True
    )
    molecule_features = molecular_features_from_molecule(
        parse_smiles("CCO"), n_bits=128, include_descriptors=True
    )

    np.testing.assert_array_equal(molecule_features, smiles_features)
