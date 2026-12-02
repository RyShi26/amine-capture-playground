# Build the candidate library (the "500+ molecules") 
#
# These molecules come from the repo's screening/ set: real amine structures the
# paper generated but never labeled. We do NOT add them to the training data
# (they have no measured target). Instead we PREDICT on them — capture rate,
# uncertainty, and applicability-domain status — to build a screening leaderboard.
#
# Run from the project root:  python app/build_candidate_library.py

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).parent))
from features import featurize, mol_from_smiles
from ad import check_domain
from units import rate_ratio, sort_by_speed

SCREEN_DIR = Path(__file__).parent.parent / "CO2_chemical_solvents" / "screening"
TRAIN_DATA = Path(__file__).parent.parent / "CO2_chemical_solvents" / "data" / "IA22+OPERA.csv"
OUT = Path(__file__).parent / "candidate_library.csv"
MDEA_SMILES = "CN(CCO)CCO"

bundle = pickle.load(open(Path(__file__).parent / "model.pkl", "rb"))
rf = bundle["model"]


def canonical(smi):
    """Canonical SMILES, so the same molecule written two different ways still matches."""
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(mol) if mol else None


def predict_with_uncertainty(smi):
    x = featurize(smi).reshape(1, -1)
    per_tree = np.array([t.predict(x)[0] for t in rf.estimators_])
    return float(per_tree.mean()), float(per_tree.std())


# Gather unique SMILES from the tertiary-amine (IA*) screening files — the family
# the model was trained on, so screening stays inside the applicability domain.
print("Reading screening SMILES from IA* files...")
smiles_set = set()
for f in sorted(SCREEN_DIR.glob("IA[23]*+OPERA_screen.csv")):
    col = pd.read_csv(f, usecols=["std_smiles"])["std_smiles"]
    smiles_set.update(col.tolist())
print(f"  {len(smiles_set)} unique candidate molecules")

# The screening set overlaps with the 124 training molecules. A "discovery" that
# is actually one of those is the model reciting a label it memorised during
# training, not a genuine prediction — flag it so the app can exclude it.
train_canon = {canonical(s) for s in pd.read_csv(TRAIN_DATA, usecols=["std_smiles"])["std_smiles"]}
print(f"  {len(train_canon)} of them are training molecules (will be flagged, not excluded here)")

mdea_pred, _ = predict_with_uncertainty(MDEA_SMILES)
print(f"  MDEA reference prediction = {mdea_pred:.3f}")

rows = []
skipped = 0
for i, smi in enumerate(sorted(smiles_set), start=1):
    mol = mol_from_smiles(smi)
    if mol is None:
        skipped += 1
        continue
    pred, std = predict_with_uncertainty(smi)
    dom = check_domain(smi, bundle["ad_ranges"])
    rows.append({
        "std_smiles": smi,
        "pred_CompRate_ylog": round(pred, 4),
        "uncertainty_std": round(std, 4),
        # Note the direction: CompRate_ylog is -log10(rate), so a *lower* prediction
        # is faster. See app/units.py for the evidence behind this.
        "vs_MDEA_x": round(rate_ratio(pred, mdea_pred), 3),
        "domain": dom["verdict"],
        "in_domain": dom["in_domain"],
        "n_props_outside": dom["n_outside"],
        "is_training_molecule": Chem.MolToSmiles(mol) in train_canon,
    })
    if i % 200 == 0:
        print(f"  scored {i}/{len(smiles_set)}")

df = sort_by_speed(pd.DataFrame(rows)).reset_index(drop=True)
df.to_csv(OUT, index=False)

n_beat = int((df["vs_MDEA_x"] > 1).sum())
n_beat_trusted = int(((df["vs_MDEA_x"] > 1) & df["in_domain"]).sum())
n_beat_novel = int(((df["vs_MDEA_x"] > 1) & df["in_domain"] & ~df["is_training_molecule"]).sum())
print(f"\nSaved {len(df)} candidates -> {OUT}  ({skipped} unparseable skipped)")
print(f"Predicted to beat MDEA: {n_beat}  (of those, in-domain: {n_beat_trusted}; "
      f"in-domain AND not a training molecule: {n_beat_novel})")
print("\nTop 5 in-domain, genuinely novel candidates:")
top = df[df["in_domain"] & ~df["is_training_molecule"]].head(5)
for _, r in top.iterrows():
    print(f"  {r['std_smiles']:<28} {r['vs_MDEA_x']:.2f}x MDEA  (±{r['uncertainty_std']:.2f})")
