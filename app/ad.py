# Applicability domain (AD) — Day 19.
#
# A model can only be trusted on molecules similar to the ones it trained on.
# "Applicability domain" is the region of chemistry the model has actually seen.
# We use two complementary checks:
#
#   1. Bounding-box (the paper's method): for each descriptor, is the molecule's
#      value inside the [min, max] range spanned by the 124 training molecules?
#      A molecule outside the box on some descriptor is an extrapolation on that
#      property — the model is guessing there.
#
#   2. Structural gate: every training molecule is a *tertiary* amine, so a
#      primary/secondary amine is out of domain no matter what the box says
#      (it reacts with CO2 by a different mechanism entirely).

import numpy as np

from features import RDKIT_FEATURES, mol_from_smiles, rdkit_descriptors


def amine_class_counts(mol) -> dict:
    """Count primary / secondary / tertiary amine nitrogens."""
    counts = {"primary": 0, "secondary": 0, "tertiary": 0}
    for atom in mol.GetAtoms():
        if atom.GetSymbol() == "N":
            kind = {2: "primary", 1: "secondary", 0: "tertiary"}.get(atom.GetTotalNumHs())
            if kind:
                counts[kind] += 1
    return counts


def check_domain(smiles, ad_ranges):
    """Return an applicability-domain verdict for one SMILES.

    ad_ranges: dict {descriptor_name: (min, max)} from the training set,
               stored in the model bundle by build_model.py.

    Returns a dict with the verdict and the specifics behind it.
    """
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None

    desc = rdkit_descriptors(mol)
    outside = []
    for name in RDKIT_FEATURES:
        lo, hi = ad_ranges[name]
        if desc[name] < lo or desc[name] > hi:
            outside.append((name, desc[name], lo, hi))

    classes = amine_class_counts(mol)
    is_tertiary_only = classes["primary"] == 0 and classes["secondary"] == 0 and classes["tertiary"] > 0

    in_box = len(outside) == 0
    in_domain = in_box and is_tertiary_only

    if in_domain:
        verdict, reason = "in domain", "Similar to the molecules the model trained on."
    elif not is_tertiary_only:
        verdict, reason = "out of domain", (
            "The model only saw tertiary amines; this molecule has "
            "primary/secondary amine groups, which capture CO2 by a different mechanism."
        )
    else:
        verdict, reason = "borderline", (
            f"{len(outside)} of {len(RDKIT_FEATURES)} molecular properties fall outside "
            "the range the model trained on — treat the prediction as an extrapolation."
        )

    return {
        "verdict": verdict,          # "in domain" | "borderline" | "out of domain"
        "in_domain": in_domain,
        "reason": reason,
        "classes": classes,
        "n_outside": len(outside),
        "outside": outside,          # list of (descriptor, value, train_min, train_max)
    }
