# Amine Capture Project — Schedule

Weekly Zoom check-ins with professor. Self-paced daily work.

---

## Week 1 — Setup & Chemistry Foundations (Days 1–5)

| Day | Goal |
|-----|------|
| Day 1 | Clone repo, open notebooks in VS Code, explore data files, understand what SMILES strings are |
| Day 2 | Set up conda environment, install RDKit, run `Features.ipynb` successfully |
| Day 3 | Learn amine chemistry basics: primary vs. secondary vs. tertiary amines, what pKa means, why some amines grab CO2 faster |
| Day 4 | Explore the data CSVs in pandas — how many molecules? What columns? Plot distributions |
| Day 5 | Add at least 5–10 new amine rows to a curated CSV with source DOIs (look up MEA, DEA, MDEA, PZ from literature) |

**Week 1 checkpoint (Zoom):** Show curated dataset, explain what the data represents.

---

## Week 2 — Data & Visualization (Days 6–10)

| Day | Goal |
|-----|------|
| Day 6 | Use RDKit to draw molecule structures from SMILES strings |
| Day 7 | Make fingerprints (Morgan fingerprints) — understand what they are |
| Day 8 | Visualize: scatter plots of capture rate vs. pKa, histograms, correlation matrix |
| Day 9 | Identify and explain outliers in the dataset |
| Day 10 | Write a clean summary notebook combining: data loading → cleaning → visualization |

**Week 2 checkpoint (Zoom):** Light update — share EDA notebook with charts.

---

## Week 3 — Machine Learning (Days 11–15)

| Day | Goal |
|-----|------|
| Day 11 | Train/test split — understand WHY you must never train and test on the same data |
| Day 12 | Train a Random Forest model, get R² and MAE |
| Day 13 | Cross-validation (5-fold) — understand what it means and why it matters |
| Day 14 | Feature importance — which molecular properties matter most? |
| Day 15 | Run the existing `Modelling_Comprate.ipynb` and compare your model to theirs |

**Week 3 checkpoint (Zoom):** Most important check-in — show model metrics, catch any data leakage early.

---

## Week 4 — App Building (Days 16–20)

| Day | Goal |
|-----|------|
| Day 16 | Learn Streamlit basics (Python, ~30-line hello world app) |
| Day 17 | Build: paste a SMILES string → draw the molecule |
| Day 18 | Add: predict capture rate, show comparison bar chart vs. MEA/DEA/MDEA/PZ |
| Day 19 | Add: "is this molecule in the applicability domain?" warning |
| Day 20 | Polish UI — make it look good and easy to use |

**Week 4 checkpoint (Zoom):** Light update — demo the working local app.

---

## Week 5 — Deploy & Present (Days 21–25)

| Day | Goal |
|-----|------|
| Day 21 | Push everything to GitHub with a clean README and environment file |
| Day 22 | Deploy app to Vercel or Streamlit Cloud |
| Day 23 | Write up screening results: which 3 molecules "beat MDEA"? Why? |
| Day 24 | Build 10-minute talk slides |
| Day 25 | Practice talk out loud, record yourself, adjust |

**Week 5 checkpoint (Zoom):** Final review — run through 10-minute talk, get feedback before presenting.

---

## Professor Meeting Summary

| Meeting | When | What to Show |
|---------|------|--------------|
| Check-in 1 | End of Week 1 | Curated dataset, explain the data |
| Check-in 2 | End of Week 3 | Trained model with R² and MAE metrics |
| Check-in 3 | End of Week 5 | Full 10-minute practice talk |
