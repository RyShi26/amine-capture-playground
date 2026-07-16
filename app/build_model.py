# Build the app's Random Forest model.
#
#   - train_deployable_bundle(): the model the app actually uses (descriptors +
#     Morgan fingerprint). Importable, so the app can rebuild it on first run if
#     app/model.pkl is missing (e.g. on Streamlit Cloud, which clones the repo
#     but doesn't have the locally-built pickle).
#   - main(): the full Day-18 analysis — validate the descriptors against the
#     dataset, compare three feature sets with 5x5 CV, then save the bundle.
#
# Run the analysis from the project root:  python app/build_model.py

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


def load_training():
    """Return (df, y, ours) where `ours` is our RDKit descriptors for each molecule."""
    df = pd.read_csv(DATA)
    y = df["CompRate_ylog"]
    ours = pd.DataFrame([rdkit_descriptors(mol_from_smiles(s)) for s in df["std_smiles"]])
    return df, y, ours


def pooled_cv(X, y, n_splits=5, n_repeats=5):
    """Paper's protocol: pooled out-of-fold Q2 per repeat -> (Q2 mean, Q2 std, MAE)."""
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=0)
    oof = np.zeros(len(y))
    q2s, maes = [], []
    for fold, (tr, te) in enumerate(rkf.split(X), start=1):
        m = RandomForestRegressor(random_state=42, n_jobs=-1)
        m.fit(X[tr], y.iloc[tr])
        oof[te] = m.predict(X[te])
        if fold % n_splits == 0:
            q2s.append(r2_score(y, oof))
            maes.append(mean_absolute_error(y, oof))
    return float(np.mean(q2s)), float(np.std(q2s)), float(np.mean(maes))


def train_deployable_bundle(save=True, verbose=False):
    """Train the app's model (descriptors + Morgan) on all molecules; return the bundle."""
    df, y, ours = load_training()
    X_full = np.vstack([featurize(s, use_morgan=True) for s in df["std_smiles"]])

    q2_mean, q2_std, mae = pooled_cv(X_full, y)
    if verbose:
        print(f"descriptors + Morgan: Q2 = {q2_mean:.3f} (std {q2_std:.3f})  MAE = {mae:.3f}")

    final = RandomForestRegressor(random_state=42, n_jobs=-1)
    final.fit(X_full, y)

    # Applicability-domain bounding box: min/max of each descriptor over training.
    ad_ranges = {name: (float(ours[name].min()), float(ours[name].max())) for name in RDKIT_FEATURES}

    bundle = {
        "model": final,
        "variant": "descriptors + Morgan (536)",
        "use_morgan": True,
        "feature_names": feature_names(use_morgan=True),
        "ad_ranges": ad_ranges,
        "cv_q2_mean": q2_mean,
        "cv_q2_std": q2_std,
        "cv_mae": mae,
        "target": "CompRate_ylog",
        "n_train": len(y),
    }
    if save:
        with open(OUT, "wb") as f:
            pickle.dump(bundle, f)
    return bundle


def main():
    """Full analysis: descriptor validation + 3-variant CV comparison, then save."""
    df, y, ours = load_training()

    print("=== Descriptor replication check (max |ours - dataset|) ===")
    mismatched = []
    for col in RDKIT_FEATURES:
        diff = (ours[col] - df[col]).abs().max()
        if diff >= 1e-4:
            mismatched.append(col)
        print(f"  {'OK ' if diff < 1e-4 else 'MISMATCH'} {col:<18} max diff = {diff:.6f}")
    if mismatched:
        print(f"\nWARNING: {len(mismatched)} columns do not match: {mismatched}")
        print("The app model uses OUR definitions consistently (train & predict), so predictions")
        print("stay valid; the mismatch just means we diverge from the paper's exact descriptor code.")

    X_desc = ours[RDKIT_FEATURES].to_numpy(dtype=float)
    X_full = np.vstack([featurize(s, use_morgan=True) for s in df["std_smiles"]])
    X_morgan = X_full[:, len(RDKIT_FEATURES):]
    variants = {
        "RDKit descriptors only (24)": X_desc,
        "Morgan fingerprint only (512)": X_morgan,
        "descriptors + Morgan (536)": X_full,
    }

    print("\n=== Pooled 5x5 CV comparison (paper protocol, RF default settings) ===")
    for name, X in variants.items():
        q2_mean, q2_std, mae = pooled_cv(X, y)
        print(f"  {name:<32} Q2 = {q2_mean:.3f} (std {q2_std:.3f})   MAE = {mae:.3f}")
    print("\n  Reference points: full 41 OPERA features Q2 = 0.616; paper ensemble Q2 = 0.646")

    bundle = train_deployable_bundle(save=True)
    print(f"\nSaved -> {OUT}  (CV Q2 {bundle['cv_q2_mean']:.3f}, MAE {bundle['cv_mae']:.3f})")


if __name__ == "__main__":
    main()
