# SMILES -> feature vector for the Amine Capture Playground.
#
# The paper's model uses 41 descriptors, but many come from OPERA (an external
# QSAR program) that we cannot run on molecules a user invents in the app.
# So the app uses its own model, trained ONLY on features that RDKit can compute
# straight from a SMILES string. The descriptor definitions below replicate the
# dataset's columns exactly (validated against IA22+OPERA.csv by build_model.py);
# Morgan fingerprint bits add back some of the structural signal the OPERA
# pKa predictions carried.

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors, rdFingerprintGenerator

# Descriptor columns of IA22+OPERA.csv we can reproduce from SMILES alone
RDKIT_FEATURES = [
    "MolWeight", "nbAtoms", "nbHeavyAtoms", "nbRing", "nbRotBd",
    "nbHBdAcc", "ndHBdDon", "TopoPolSurfAir", "MolarRefract",
    "nbNring", "frac_OS_N", "frac_N", "frac_OS_atoms", "frac_ring_N",
    "frac_Nring_atoms", "frac_ring_atoms",
    "CN", "CC", "CO", "C", "N", "O", "CS", "S",
]

MORGAN_BITS = 512
MORGAN_RADIUS = 2


def mol_from_smiles(smiles: str):
    """Parse SMILES, returning an RDKit Mol or None if invalid."""
    if not smiles or not smiles.strip():
        return None
    return Chem.MolFromSmiles(smiles.strip())


def rdkit_descriptors(mol) -> dict:
    """Replicate the dataset's RDKit-computable descriptor columns."""
    molH = Chem.AddHs(mol)
    counts = {s: sum(1 for a in mol.GetAtoms() if a.GetSymbol() == s)
              for s in ("C", "N", "O", "S")}

    # bond-type counts (heavy-atom pairs, order-insensitive), like the CN/CC/... columns
    bonds = {"CN": 0, "CC": 0, "CO": 0, "CS": 0}
    for b in mol.GetBonds():
        pair = "".join(sorted((b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol())))
        if pair in bonds:
            bonds[pair] += 1

    # the dataset counts 'N1' occurrences in the canonical SMILES (see Features.ipynb)
    nb_n_ring = Chem.MolToSmiles(mol).count("N1")

    nb_atoms = molH.GetNumAtoms()
    nb_n = max(counts["N"], 1)  # every amine has >=1 N; guard div-by-zero anyway
    nb_ring = rdMolDescriptors.CalcNumRings(mol)

    d = {
        "MolWeight": Descriptors.ExactMolWt(mol),
        "nbAtoms": nb_atoms,
        "nbHeavyAtoms": mol.GetNumHeavyAtoms(),
        "nbRing": nb_ring,
        "nbRotBd": Descriptors.NumRotatableBonds(mol),
        "nbHBdAcc": Descriptors.NumHAcceptors(mol),
        "ndHBdDon": Descriptors.NumHDonors(mol),
        "TopoPolSurfAir": Descriptors.TPSA(mol),
        "MolarRefract": Crippen.MolMR(mol),
        "nbNring": nb_n_ring,
        "frac_OS_N": (counts["O"] + counts["S"]) / nb_n,
        "frac_N": counts["N"] / nb_atoms,
        "frac_OS_atoms": (counts["O"] + counts["S"]) / nb_atoms,
        "frac_ring_N": nb_n_ring / nb_n,
        "frac_Nring_atoms": nb_n_ring / nb_n,
        "frac_ring_atoms": nb_ring / nb_atoms,
        "CN": bonds["CN"], "CC": bonds["CC"], "CO": bonds["CO"], "CS": bonds["CS"],
        "C": counts["C"], "N": counts["N"], "O": counts["O"], "S": counts["S"],
    }
    return d


_morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)


def morgan_bits(mol) -> np.ndarray:
    """Morgan fingerprint (radius 2) as a 0/1 array of length MORGAN_BITS."""
    return np.array(_morgan_gen.GetFingerprint(mol), dtype=np.uint8)


def featurize(smiles: str, use_morgan: bool = True):
    """Full feature vector (descriptors [+ Morgan bits]) for one SMILES, or None."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    desc = rdkit_descriptors(mol)
    x = [desc[k] for k in RDKIT_FEATURES]
    if use_morgan:
        x = np.concatenate([x, morgan_bits(mol)])
    return np.asarray(x, dtype=float)


def feature_names(use_morgan: bool = True):
    names = list(RDKIT_FEATURES)
    if use_morgan:
        names += [f"fp_{i}" for i in range(MORGAN_BITS)]
    return names
