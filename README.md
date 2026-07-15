# Amine Capture Playground

A machine-learning project on **CO2 capture by amine solvents**: learn from known amines,
predict which molecular structures capture CO2 fastest, and explore candidates in an
interactive app that compares them against the industrial benchmark **MDEA**
(N-methyldiethanolamine).

Built on the dataset and notebooks from
[Rolov et al., *CO2_chemical_solvents*](https://github.com/AxelRolov/CO2_chemical_solvents)
("Design of new chemical solvents for CO2 absorption using molecular simulations and
machine learning").

---

## The science in one paragraph

Power plants and factories emit CO2. Amine scrubbing captures it: a liquid amine grabs CO2,
then is heated to release it and be reused. The design tension is a trade-off — capture CO2
**fast**, but without needing **too much energy to regenerate** the solvent. This project turns
that into an ML game: given a molecule's structure (a SMILES string), predict its CO2 capture
rate, and screen new structures for ones that might beat MDEA.

---

## What's here

| Path | What it is |
|------|-----------|
| `CO2_chemical_solvents/data/` | Learning set — **124 tertiary amines** with computed targets (`CompRate_ylog`, `dG_MD_ylog`) and molecular descriptors |
| `CO2_chemical_solvents/data/curated_amines.csv` | Hand-curated set of 10 named industrial amines with **literature sources (DOIs)** |
| `CO2_chemical_solvents/src/01_EDA.ipynb` | Exploratory data analysis: cleaning, outliers, correlations |
| `CO2_chemical_solvents/src/02_Modelling.ipynb` | Train/test split, Random Forest, cross-validation, feature importance, comparison to the paper |
| `app/features.py` | Turn any SMILES into model features (RDKit descriptors + Morgan fingerprint) |
| `app/build_model.py` | Train + cross-validate the app's model, save `model.pkl` |
| `app/build_candidate_library.py` | Score 945 screening candidates → `candidate_library.csv` |
| `app/ad.py` | Applicability-domain check (is a molecule in the region the model learned?) |
| `app/amine_playground.py` | **The Streamlit app** — test a molecule, or browse the screening leaderboard |
| `learning_log.md` | Daily log of what was built and learned |

---

## Run it from scratch

```bash
# 1. Create and activate the environment
conda env create -f environment.yml
conda activate amine-project

# 2. Build the model and the candidate library (both are generated, not committed)
python app/build_model.py
python app/build_candidate_library.py

# 3. Launch the app
streamlit run app/amine_playground.py
```

Then open http://localhost:8501.

> **Note:** Streamlit apps must be launched with `streamlit run`, not `python app/amine_playground.py`.
> Notebooks run with the `amine-project` Jupyter kernel. Both need the environment activated.

---

## The model, honestly

- **Algorithm:** Random Forest regressor (scikit-learn).
- **Target:** `CompRate_ylog`, a log-scale CO2 capture rate.
- **Features:** only what RDKit can compute from a SMILES string (24 descriptors + a 512-bit
  Morgan fingerprint) — so the app works on molecules a user invents. The original paper's
  best feature (an OPERA-predicted pKa) needs external software and isn't used here.
- **Performance (5×5 repeated cross-validation, pooled):** Q² ≈ 0.44, MAE ≈ 0.15 log units.
  The paper's full model reaches Q² ≈ 0.65; the gap is the price of dropping the pKa feature.
- **Applicability domain:** all 124 training molecules are *tertiary* amines, so the app flags
  primary/secondary amines and structures whose properties fall outside the training range as
  extrapolations.

Predictions are leads, not verdicts. The screening leaderboard ranks candidates worth
confirming with simulation or experiment — it is not a claim that they *will* beat MDEA.
