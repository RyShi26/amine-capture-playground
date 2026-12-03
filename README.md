# Amine Capture Playground

By Ryan Shi · Mentored by Dr. Hongliang Xin, Virginia Tech

**Live app:** https://amine-capture-playground.streamlit.app/

A machine-learning project on **CO2 capture by amine solvents**: learn from known amines,
predict which molecular structures capture CO2 fastest, and explore candidates in an
interactive app that compares them against the industrial benchmark **MDEA**
(N-methyldiethanolamine).

Built on the dataset and notebooks from
[Rolov et al., *CO2_chemical_solvents*](https://github.com/AxelRolov/CO2_chemical_solvents)
("Design of new chemical solvents for CO2 absorption using molecular simulations and
machine learning").

**Full write-up:** [RESEARCH.md](RESEARCH.md) — background, methods, results, limitations, and
references, in research-paper form.

---

## The Science (in a brief paragraph)

Power plants and factories emit CO2. Amine scrubbing captures it: a liquid amine grabs CO2,
then is heated to release it and be reused. The design tension is a trade-off — capture CO2
**fast**, but without needing **too much energy to regenerate** the solvent. This project turns
that into an ML game: given a molecule's structure (a SMILES string), predict its CO2 capture
rate, and screen new structures for ones that might beat MDEA.

---

## What's here

| Path | What it is |
|------|-----------|
| `RESEARCH.md` | The full research write-up — background, methods, results, limitations, references |
| `CO2_chemical_solvents/data/` | Learning set — **124 tertiary amines** with computed targets (`CompRate_ylog`, `dG_MD_ylog`) and molecular descriptors |
| `CO2_chemical_solvents/data/curated_amines.csv` | Hand-curated set of 10 named industrial amines with **literature sources (DOIs)** |
| `CO2_chemical_solvents/src/01_EDA.ipynb` | Exploratory data analysis: cleaning, outliers, correlations |
| `CO2_chemical_solvents/src/02_Modelling.ipynb` | Train/test split, Random Forest, cross-validation, feature importance, comparison to the paper |
| `app/features.py` | Turn any SMILES into model features (RDKit descriptors + Morgan fingerprint) |
| `app/build_model.py` | Train + cross-validate the app's model, save `model.pkl` |
| `app/build_candidate_library.py` | Score 945 screening candidates → `candidate_library.csv` |
| `app/ad.py` | Applicability-domain check (is a molecule in the region the model learned?) |
| `app/units.py` | The target's sign convention (`CompRate_ylog` — **lower is faster**), in one place |
| `app/amine_playground.py` | **The Streamlit app** — test a molecule, build one, or browse the screening leaderboard |
| `app/screen_candidates.py` | Builds a real shortlist (novelty + domain + uncertainty + regeneration trade-off filters), not just "biggest predicted number" |
| `results_screening/` | Output of the above: `candidates_scored.csv` (all 945, fully annotated) and `shortlist.csv` (the 89 that survive every filter) |

---

## Run it from scratch

```bash
# 1. Create and activate the environment
conda env create -f environment-dev.yml
conda activate amine-project

# 2. Build the model (generated, not committed — candidate_library.csv IS committed,
#    so you only need to re-run this if you change the model or the screening set)
python app/build_model.py
python app/build_candidate_library.py

# 3. (Optional) Run the full screening analysis -> results_screening/
python app/screen_candidates.py

# 4. Launch the app
streamlit run app/amine_playground.py
```

Then open http://localhost:8501.

> **Note:** Streamlit apps must be launched with `streamlit run`, not `python app/amine_playground.py`.
> Notebooks run with the `amine-project` Jupyter kernel. Both need the environment activated.

---

## The model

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

---

## Screening results

Of the 945 screening candidates, **522** are predicted to beat MDEA — but a "top predicted
number" leaderboard hides two problems: **124 of the 945 are the same molecules the model
trained on** (a high score there is memorization, not discovery), and the ± uncertainty band
means some of the remaining 522 only "beat" MDEA within the model's noise.

`app/screen_candidates.py` runs the real funnel:

| Filter | Candidates remaining |
|---|---|
| Scored | 945 |
| Predicted faster than MDEA | 522 |
| …and not a training molecule | 453 |
| …and inside the applicability domain | 295 |
| …and still faster even at the pessimistic end of the error bar | **89** |

The top candidate, `OCCCN1CCCCC1CO` (a hydroxymethyl-piperidine), is predicted at **2.26×
MDEA** (conservatively, 1.63×). The script also trains a second model for `dG_MD_ylog`
(regeneration energy — capture speed and regeneration cost are ~96% correlated, the core
trade-off in amine scrubbing) and ranks the same 89 survivors by *speed relative to their
binding strength*, not raw speed — a better argument for "interesting" than the biggest
number alone. Full output: `results_screening/shortlist.csv`.

---

## Deploy (Streamlit Community Cloud)

The app is live at **https://amine-capture-playground.streamlit.app/**, hosted on
**Streamlit Community Cloud** (free). Vercel isn't used because Streamlit needs a persistent
Python server, while Vercel is serverless.

To deploy your own copy:

1. Push this repo to GitHub (public).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. **New app** → pick this repo, branch `main`, main file `app/amine_playground.py`.
4. Deploy. The cloud installs `requirements.txt` (pip, incl. RDKit) and runs the app.

Notes:
- `app/model.pkl` is **not** committed — the app rebuilds it on first run from the
  committed training CSV (`load_model()` in `app/amine_playground.py`). So a fresh deploy
  works with no extra steps; the first page load just takes a few seconds longer.
- The screening leaderboard reads the committed `app/candidate_library.csv`, so it works on
  the cloud without the (gitignored, ~200 MB) raw screening files.
- `requirements.txt` is for the cloud (pip); `environment-dev.yml` is for local dev (conda).
  **Important:** keep the conda file named something other than `environment.yml` — Streamlit
  Community Cloud auto-detects a root-level `environment.yml` and switches to solving a full
  conda environment instead of using `requirements.txt`, which can hang for 30+ minutes
  resolving conda-forge packages (this happened on first deploy; renaming the file fixed it).
