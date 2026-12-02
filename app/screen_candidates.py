# Day 23 — screening: which molecules actually beat MDEA?
#
# A leaderboard sorted by one predicted number is not a shortlist. This script
# applies four filters that a "top predicted value" ranking would miss:
#
#   1. SIGN. CompRate_ylog is -log10(rate), so fastest = LOWEST. (See units.py.)
#   2. NOVELTY. All 124 training molecules also appear in the 945-molecule
#      screening set. A "discovery" that is a training molecule is just the model
#      reciting a label it memorised, so those are excluded.
#   3. APPLICABILITY DOMAIN. Keep only molecules inside the chemistry the model
#      has actually seen.
#   4. THE TRADE-OFF. Capture rate and binding strength are ~96% correlated: the
#      fastest amines are usually the most expensive to regenerate. So we also
#      model dG_MD_ylog and look for molecules that are fast *relative to* how
#      tightly they hold CO2 — a better argument than raw speed.
#
# Run from the project root:  python app/screen_candidates.py

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).parent))
from features import featurize
from build_model import pooled_cv
from units import rate_ratio

APP_DIR = Path(__file__).parent
DATA = APP_DIR.parent / "CO2_chemical_solvents" / "data" / "IA22+OPERA.csv"
RESULTS = APP_DIR.parent / "results_screening"
MDEA = "CN(CCO)CCO"


def per_tree(model, smi):
    x = featurize(smi).reshape(1, -1)
    vals = np.array([t.predict(x)[0] for t in model.estimators_])
    return float(vals.mean()), float(vals.std())


def main():
    RESULTS.mkdir(exist_ok=True)
    bundle = pickle.load(open(APP_DIR / "model.pkl", "rb"))
    rate_model = bundle["model"]

    train = pd.read_csv(DATA)
    feats = [featurize(s) for s in train.std_smiles]
    keep = [f is not None for f in feats]
    if not all(keep):
        print(f"  skipping {keep.count(False)} unparseable training SMILES")
        train = train[keep].reset_index(drop=True)
    X = np.vstack([f for f, k in zip(feats, keep) if k])

    # ---- a second model, for the regeneration side of the trade-off ----------
    print("Training the dG (binding strength) model...")
    y_dg = train["dG_MD_ylog"]
    q2, q2s, mae = pooled_cv(X, y_dg)
    print(f"  dG model 5x5 CV: Q2 = {q2:.3f} (std {q2s:.3f}), MAE = {mae:.4f}")
    dg_model = RandomForestRegressor(random_state=42, n_jobs=-1).fit(X, y_dg)

    # ---- the trade-off line: how fast is 'normal' for a given binding strength?
    # Fit CompRate_ylog ~ dG_MD_ylog on the training set. A molecule below the
    # line is faster than its binding strength alone would predict.
    slope, intercept = np.polyfit(train["dG_MD_ylog"], train["CompRate_ylog"], 1)
    r = np.corrcoef(train["dG_MD_ylog"], train["CompRate_ylog"])[0, 1]
    print(f"  trade-off line: CompRate = {slope:.3f} * dG + {intercept:.3f}   (r = {r:.3f})")

    # ---- score the candidates ----------------------------------------------
    cand = pd.read_csv(APP_DIR / "candidate_library.csv")
    mdea_rate, _ = per_tree(rate_model, MDEA)
    mdea_dg, _ = per_tree(dg_model, MDEA)
    print(f"  MDEA reference: rate_ylog = {mdea_rate:.3f}, dG_ylog = {mdea_dg:.3f}")

    print(f"Scoring {len(cand)} candidates on the dG model...")
    dg_pred = [per_tree(dg_model, s)[0] for s in cand.std_smiles]
    cand["pred_dG_ylog"] = np.round(dg_pred, 4)

    # is_training_molecule is already computed in candidate_library.csv (by
    # build_candidate_library.py), against this same training file.

    # Conservative speed: assume the pessimistic end of the tree spread.
    # Lower ylog = faster, so the pessimistic case is pred + std.
    cand["vs_MDEA_conservative"] = [
        round(rate_ratio(p + s, mdea_rate), 3)
        for p, s in zip(cand.pred_CompRate_ylog, cand.uncertainty_std)
    ]
    # How much faster than the trade-off line predicts (negative = better).
    cand["tradeoff_residual"] = np.round(
        cand.pred_CompRate_ylog - (slope * cand.pred_dG_ylog + intercept), 4
    )
    # Binding strength relative to MDEA. Lower dG_ylog = stronger binding =
    # harder to regenerate, so positive here means EASIER to regenerate than MDEA.
    cand["dG_vs_MDEA"] = np.round(cand.pred_dG_ylog - mdea_dg, 4)

    cand.to_csv(RESULTS / "candidates_scored.csv", index=False)

    # ---- the funnel ---------------------------------------------------------
    print("\n=== Screening funnel ===")
    steps = [("scored", cand)]
    faster = cand[cand.vs_MDEA_x > 1]
    steps.append(("predicted faster than MDEA", faster))
    novel = faster[~faster.is_training_molecule]
    steps.append(("...and not a training molecule", novel))
    indom = novel[novel.in_domain]
    steps.append(("...and inside the applicability domain", indom))
    robust = indom[indom.vs_MDEA_conservative > 1]
    steps.append(("...and still faster at the pessimistic end of the error bar", robust))
    for label, d in steps:
        print(f"  {len(d):>4}  {label}")

    shortlist = robust.sort_values("pred_CompRate_ylog").reset_index(drop=True)
    shortlist.to_csv(RESULTS / "shortlist.csv", index=False)

    print("\n=== Top 12 survivors, ranked by predicted speed ===")
    cols = ["std_smiles", "vs_MDEA_x", "vs_MDEA_conservative", "uncertainty_std",
            "dG_vs_MDEA", "tradeoff_residual"]
    print(shortlist.head(12)[cols].to_string(index=False))

    print("\n=== Same survivors, ranked by the trade-off (fast for their binding strength) ===")
    print(shortlist.sort_values("tradeoff_residual").head(12)[cols].to_string(index=False))

    print(f"\nWrote {RESULTS/'candidates_scored.csv'} and {RESULTS/'shortlist.csv'}")


if __name__ == "__main__":
    main()
