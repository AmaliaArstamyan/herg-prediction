import numpy as np
from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold


def parse_smiles(smiles: str):
    """Parse a SMILES string, returning None when it is invalid."""
    if not smiles or not smiles.strip():
        return None
    return Chem.MolFromSmiles(smiles.strip())


def morgan_fingerprint(
    smiles: str, radius: int = 2, n_bits: int = 2048
) -> np.ndarray:
    molecule = parse_smiles(smiles)
    if molecule is None:
        raise ValueError("Invalid SMILES string.")

    return morgan_fingerprint_from_molecule(molecule, radius, n_bits)


def morgan_fingerprint_from_molecule(molecule, radius=2, n_bits=2048):
    if molecule is None:
        raise ValueError("Invalid molecule.")
    fingerprint = AllChem.GetMorganFingerprintAsBitVect(
        molecule, radius, nBits=n_bits
    )
    result = np.zeros((n_bits,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fingerprint, result)
    return result


def morgan_count_fingerprint(
    smiles: str, radius: int = 2, n_bits: int = 2048
) -> np.ndarray:
    """Return hashed Morgan feature occurrence counts instead of binary presence."""
    molecule = parse_smiles(smiles)
    if molecule is None:
        raise ValueError("Invalid SMILES string.")

    fingerprint = AllChem.GetHashedMorganFingerprint(
        molecule, radius, nBits=n_bits
    )
    result = np.zeros((n_bits,), dtype=np.int32)
    DataStructs.ConvertToNumpyArray(fingerprint, result)
    return result


def scaffold_key(smiles: str) -> str:
    molecule = parse_smiles(smiles)
    if molecule is None:
        raise ValueError("Invalid SMILES string.")

    scaffold = MurckoScaffold.GetScaffoldForMol(molecule)
    scaffold_smiles = Chem.MolToSmiles(scaffold, canonical=True)
    if scaffold_smiles:
        return scaffold_smiles
    return f"acyclic:{Chem.MolToSmiles(molecule, canonical=True)}"


def additional_structural_descriptors(smiles: str) -> dict[str, int]:
    """Calculate ring, aromatic-ring, and nitrogen-atom counts."""
    molecule = parse_smiles(smiles)
    if molecule is None:
        raise ValueError("Invalid SMILES string.")

    return {
        "Ring count": int(rdMolDescriptors.CalcNumRings(molecule)),
        "Aromatic ring count": int(rdMolDescriptors.CalcNumAromaticRings(molecule)),
        "Nitrogen atom count": sum(
            atom.GetAtomicNum() == 7 for atom in molecule.GetAtoms()
        ),
    }


def calculate_descriptors(smiles: str) -> dict[str, float | int]:
    """Calculate a small set of interpretable descriptors for a SMILES string."""
    molecule = parse_smiles(smiles)
    if molecule is None:
        raise ValueError("Invalid SMILES string.")

    return calculate_descriptors_from_molecule(molecule)


def calculate_descriptors_from_molecule(molecule):
    if molecule is None:
        raise ValueError("Invalid molecule.")
    return {
        "Molecular weight (Da)": round(Descriptors.MolWt(molecule), 2),
        "cLogP": round(Descriptors.MolLogP(molecule), 2),
        "TPSA (A^2)": round(Descriptors.TPSA(molecule), 2),
        "Hydrogen-bond donors": int(Lipinski.NumHDonors(molecule)),
        "Hydrogen-bond acceptors": int(Lipinski.NumHAcceptors(molecule)),
        "Rotatable bonds": int(Lipinski.NumRotatableBonds(molecule)),
    }


def molecular_features(smiles: str, radius=2, n_bits=2048, include_descriptors=False):
    """Build the same ordered feature vector for training and inference."""
    molecule = parse_smiles(smiles)
    if molecule is None:
        raise ValueError("Invalid SMILES string.")
    return molecular_features_from_molecule(
        molecule,
        radius=radius,
        n_bits=n_bits,
        include_descriptors=include_descriptors,
    )


def molecular_features_from_molecule(
    molecule, radius=2, n_bits=2048, include_descriptors=False
):
    """Build model features from an already parsed RDKit molecule."""
    fingerprint = morgan_fingerprint_from_molecule(
        molecule, radius=radius, n_bits=n_bits
    )
    if not include_descriptors:
        return fingerprint
    return np.concatenate([
        fingerprint,
        np.asarray(
            list(calculate_descriptors_from_molecule(molecule).values()),
            dtype=np.float32,
        ),
    ]).astype(np.float32)
