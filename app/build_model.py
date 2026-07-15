# Build the app's prediction model (Day 18).
#
# 1. Validate that features.py reproduces the dataset's descriptor columns.
# 2. Compare three feature sets with the paper's scoring protocol
#    (5x5 repeated CV, pooled out-of-fold Q2 per repeat).
# 3. Train the best variant on all 124 molecules and save it for the app.
#
# Run from the project root:  python app/build_model.py

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import RepeatedKFold

sys.path.insert(0, str(Path(__file__).parent))
from features import RDKIT_FEATURES, featurize, feature_names, mol_from_smiles, rdkit_descriptors

DATA = Path(__file__).parent.parent / "CO2_chemical_solvents" / "data" / "IA22+OPERA.csv"
OUT = Path(__file__).parent / "model.pkl"

df = pd.read_csv(DATA)
y = df["CompRate_ylog"]

# ---- 1. validation: our descriptors vs the dataset's columns -------------
print("=== Descriptor replication check (max |ours - dataset|) ===")
ours = pd.DataFrame([rdkit_descriptors(mol_from_smiles(s)) for s in df["std_smiles"]])
mismatched = []
for col in RDKIT_FEATURES:
    diff = (ours[col] - df[col]).abs().max()
    status = "OK " if diff < 1e-4 else "MISMATCH"
    if diff >= 1e-4:
        mismatched.append(col)
    print(f"  {status} {col:<18} max diff = {diff:.6f}")
if mismatched:
    print(f"\nWARNING: {len(mismatched)} columns do not match: {mismatched}")
    print("The app model will use OUR definitions consistently (train & predict),")
    print("so predictions stay valid; the mismatch just means we diverge from the paper.")

# ---- 2. compare feature sets with pooled 5x5 CV ---------------------------
X_desc = ours[RDKIT_FEATURES].to_numpy(dtype=float)
X_full = np.vstack([featurize(s, use_morgan=True) for s in df["std_smiles"]])
X_morgan = X_full[:, len(RDKIT_FEATURES):]

variants = {
    "RDKit descriptors only (24)": X_desc,
    "Morgan fingerprint only (512)": X_morgan,
    "descriptors + Morgan (536)": X_full,
}

print("\n=== Pooled 5x5 CV comparison (paper protocol, RF default settings) ===")
results = {}
for name, X in variants.items():
    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=0)
    oof = np.zeros(len(y))
    q2s, maes = [], []
    for fold, (tr, te) in enumerate(rkf.split(X), start=1):
        m = RandomForestRegressor(random_state=42, n_jobs=-1)
        m.fit(X[tr], y.iloc[tr])
        oof[te] = m.predict(X[te])
        if fold % 5 == 0:
            q2s.append(r2_score(y, oof))
            maes.append(mean_absolute_error(y, oof))
    results[name] = (np.mean(q2s), np.std(q2s), np.mean(maes))
    print(f"  {name:<32} Q2 = {np.mean(q2s):.3f} (std {np.std(q2s):.3f})   MAE = {np.mean(maes):.3f}")

print("\n  Reference points: full 41 OPERA features Q2 = 0.616; paper ensemble Q2 = 0.646")

# ---- 3. train the best deployable variant on everything and save ----------
# The app's featurize() builds "descriptors" or "descriptors + Morgan", so only
# those two can be deployed; Morgan-only above is just for insight.
deployable = {
    "RDKit descriptors only (24)": (X_desc, False),
    "descriptors + Morgan (536)": (X_full, True),
}
best_name = max(deployable, key=lambda k: results[k][0])
best_X, use_morgan = deployable[best_name]
print(f"\nBest deployable variant: {best_name} -> training final model on all {len(y)} molecules")

final = RandomForestRegressor(random_state=42, n_jobs=-1)
final.fit(best_X, y)

# Applicability-domain bounding box: min/max of each RDKit descriptor over the
# training molecules. The app uses this to tell whether a new molecule is an
# extrapolation. (Built from OUR descriptor code so it matches prediction-time.)
ad_ranges = {name: (float(ours[name].min()), float(ours[name].max()))
             for name in RDKIT_FEATURES}

bundle = {
    "model": final,
    "variant": best_name,
    "use_morgan": use_morgan,
    "feature_names": feature_names(use_morgan=use_morgan),
    "ad_ranges": ad_ranges,
    "cv_q2_mean": results[best_name][0],
    "cv_q2_std": results[best_name][1],
    "cv_mae": results[best_name][2],
    "target": "CompRate_ylog",
    "n_train": len(y),
}
with open(OUT, "wb") as f:
    pickle.dump(bundle, f)
print(f"Saved -> {OUT}  (CV Q2 {bundle['cv_q2_mean']:.3f}, MAE {bundle['cv_mae']:.3f})")
