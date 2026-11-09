# Learning Log — Amine Capture Project

---

## Day 1 — 6/24/26

### What I set up today
I installed Miniconda, conda environment, and all libraries. Additionally, I got Jupyter working on VS Code. Moreover, I successfully managed to run a real machine learning pipeline on chemistry data, which allowed me to get my first model perfomance scores and comprehend the results.

### What the model results mean in my own words
Q2 = 0.646 means that the model explains about 64.6% of the variation of CO2 capture rates across molecules. It is not perfect, but it is good enough.

### One thing that confused me
I was quite confused coming into this project, I had absolutely no idea how anything worked. However through the use of Claude Code, I managed to understand how ML worked along with what my results were. I also somewhat understand how Jupyter and Anaconda work, allowing me to inch ever so slightly closer to my goal of completing the project.

### One thing I found interesting
One thing I found interesting was that the model managed to train on around 100 molecules and still got around 65% accuracy on ones it had never seen. Moreover, I was more interested in the fact that using SMILES strings, we can allow a computer to learn from it, essentially allowing a computer to experiment with chemistry.

---

## Day 2 — 6/25/26

### What I did today
I ran "Features.ipynb" and understood what the 48 features mean. Additionally, I created a new Jupyter Notebook called "molecule_explorer.ipynb" and managed to draw real molecules with RDKit, including MEA, MDEA, and PZ. Moreover, I generated Morgan fingerprints and computed Tanimoto similarity between the molecules.

### What I learned
I learned how to draw skeletal structure notation, where carbons are hidden in the molecules. Furthermore, I learned what Morgan fingerprints are, they are circular fingerpritns that encode neighborhoods around each atom. I also learned that Tanimoto similarity is measured with a 1 or 0, where 0 is nothing in common and 1 is identical. Lastly, I understood the 48 features from "Features.ipynb" and know what they represent.

### Questions I have
- How is Tanimoto similarity calculated?
- What are the pros and cons of MEA, MDEA, and PZ for carbon capture?
- Why do we need 48 features if the SMILES string already contains all the structural information?
- Which 48 features matter the most for predicting CO2 capture?
- Why does skeletal structure hide carbons?
- How many moelcules would I need in the dataset before the molecule becomes trustworthy?
- Can a molecule be great at capturing CO2 but still be a bad industrial choice for other reasons?

---

## Day 3 — 6/26/26

### What I did today
I built and ran "01_EDA.ipynb", which acts as a standard exploratory data analysis workflow by loading, inspecting, summarizing, visualizing and looking for patterns. Moreover, I spent more time learning about primary/secondary/tertiary amines, what pKa is, why capture rates differ, and the MEA trad-off.


### Questions I have
- When I look at the distribution plots, some molecules have very high or very low CO2 capture rates that seem like outliers, should I keep them, or could they be soem of the most interesting molecules to study?
- Is 100 molecules enough for my project or would it be better to increase the amount of data?
- What does pKa actually tell us about capture rates?
- Is higher pKa always better?
- Are there molecules in my data set that could posisbly work, however would never work industrially? Should those be removed/flagged?

## Day 4 - 6/30/26

### What I did today
With the help of Claude Code, I created a curated CSV with 8 named amines and source DOI's. Moreover, I learned how the CSV will help me to ultimately create my final goal of an amine playground.

## Day 5 — 7/6/26 (Days 9-10)

### What I did today
I extended `01_EDA.ipynb` with two new sections:

**Day 9 — Outlier Detection**
- Added a proper intro header explaining what the notebook does end-to-end
- Added a **Data Cleaning** section: checked for missing values (none!) and duplicate SMILES (none)
- Added **box plots** for both target variables — the whiskers make it easy to spot outliers visually
- Used the **IQR method** to mathematically flag outliers: anything below Q1 − 1.5×IQR or above Q3 + 1.5×IQR
- Highlighted the outlier molecules on the pKa vs capture rate scatter plot in orange

**Day 10 — Clean Summary Notebook**
- Added a **Summary & Conclusions** table at the end of `01_EDA.ipynb` covering: dataset shape, target ranges, the pKa correlation (negative!), the strongest predictor, and the outlier decision
- The notebook now flows cleanly: intro → load → clean → visualize → outliers → conclusions

### What I learned
- The IQR method is a simple but robust way to flag outliers — it doesn't assume a normal distribution
- **Outliers are not automatically bad data.** Molecules with unusually high capture rates could be the most interesting discoveries. You only remove them if you can prove they are measurement errors.
- The data cleaning step confirmed 124/124 complete rows — unusual for real-world data but reassuring
- `dG_MD_ylog` (regeneration energy) has an r = 0.96 correlation with capture rate — fast amines tend to be hard to regenerate. This is the fundamental trade-off in amine scrubbing.
- The pKa correlation with capture rate is **negative** (r = −0.77), which seems backwards. But it makes sense: very high-pKa tertiary amines react via a slower base-catalysis mechanism, not carbamate formation.

### Questions I have
- Why exactly does the IQR method use 1.5× and not some other multiplier — is that arbitrary?
- If I keep all outliers in training data, will the model just learn to predict those too, even if they are flukes?
- For molecules with both fast capture AND low regen cost, is there a way to screen for them in one combined score?


skills in claude, understand ml, no oiverfitting or underfitting, psicad learn,

---

## Day 6 — 7/7/26 (Days 11–13: Train/test split, Random Forest, Cross-Validation)

### What I did today
Built `02_Modelling.ipynb` from scratch — my own model, not the paper's, so I could see how the pieces fit together before comparing to theirs on Day 15.

**Day 11 — Train/test split.** First I proved to myself why you can't grade a model on data it already memorized: I fit a Random Forest on all 124 molecules, then "tested" it on those same molecules, and got R² = 0.949 — almost perfect, and almost meaningless. Then I did it the honest way: 80% train (99 molecules) / 20% test (25 molecules), with `random_state=42` so the split is reproducible.

**Day 12 — Random Forest, R², and MAE.** Trained the model only on the training set. Train R² = 0.935, but test R² = 0.745 — a real gap, which is exactly what overfitting looks like, just not a scary amount of it given how few molecules I have. MAE on the test set was 0.134 (in the same log-scale units as CompRate_ylog). Made a predicted-vs-actual scatter plot with a diagonal reference line — points hugging the line = good predictions.

**Day 13 — 5-fold cross-validation.** Instead of trusting one lucky/unlucky 80/20 split, I split the data 5 ways and rotated which fold is "test," so every molecule gets tested exactly once. Fold R² ranged from 0.441 to 0.733 — a huge spread! Mean R² across folds = 0.564 (std 0.108), mean MAE = 0.125.

### What the numbers mean in my own words
The single train/test split told me R² ≈ 0.74, which looked pretty good. But cross-validation revealed the *real* expected performance is closer to 0.56, with a lot of fold-to-fold variance. That single split just happened to get an easier test set. With only 124 molecules, I can't fully trust one split — CV is the more honest number, and the std tells me how shaky that number still is.

### Questions I have
- Is a std of 0.108 across folds "normal" for a 124-molecule dataset, or is that a sign I need more data / better features?
- Should I report the CV mean (0.564) or the single-split number (0.745) when I show this at the Week 3 checkpoint — and do I need to explain why they differ?
- The paper's `Modelling_Comprate.ipynb` uses 5×5 *repeated* CV (25 total fits) instead of my plain 5-fold (5 fits) — does repeating the CV just reduce the variance in the reported number, or does it change anything else?

---

## Day 7 — 7/9/26 (Days 14–15: Feature importance + comparing to the paper's model)

### What I did today
Finished Week 3 by extending `02_Modelling.ipynb` with two final sections.

**Day 14 — Feature importance.** Measured which of the 41 features the Random Forest actually relies on, two ways: **impurity-based importance** (how much each feature helped at the trees' split points, measured on training data) and **permutation importance** (shuffle one feature's column in the *test* set and see how much test R² drops). Both agree: the three pKa features (`pKa_b_pred`, `pKa_b_pred_divN`, `pKa_b_pred_multN`) dominate — together ~64% of the impurity importance, and shuffling `pKa_b_pred` alone costs ~0.22 of test R². Basicity is the story, which matches the chemistry (CO2 capture is an acid-base reaction) and the r = −0.77 pKa correlation from EDA.

**Day 15 — Comparing my model to the paper's.** This answered my Day 13 question. The paper's Q² = 0.646 and my 5-fold mean R² = 0.564 turned out **not to be an apples-to-apples comparison** — they *pool* all out-of-fold predictions and compute one score (Q²), while I averaged noisy per-fold scores. When I scored my exact same Random Forest using their protocol (5×5 repeated CV, pooled Q²), it got **Q² = 0.616 (std 0.019), MAE = 0.124**. So most of the "gap" was scorekeeping. The remaining ~0.03 is what their tuned RF+XGBoost ensemble over ~30 descriptor sets buys.

**Bonus — expanded the curated dataset.** Added the two missing industrial amines to `curated_amines.csv` (now 10 rows): **DIPA** (Shell's ADIP/Sulfinol processes — pKa 8.89 and k2 ≈ 170 L/mol/s, both traced to an open-access 1992 Littel/Versteeg paper; its apparent rate constant changes with concentration because of the zwitterion mechanism, so the notes record the range) and **DGA** (Fluor Econamine process — k2 ≈ 5,500 L/mol/s from Al-Juaied & Rochelle 2006). I left DGA's pKa **blank on purpose**: I know it's ≈9.5 but couldn't access a citable measured source today — better an honest gap with a TODO than an untraceable number.

### Questions I have
- If basicity (pKa) explains most of the prediction, could a much simpler model using just the 3 pKa features do almost as well as all 41?
- The paper's applicability domain (AD) check flags ~28 molecules as "outside AD" — what does that mean for which predictions I should trust in my Week 4 app?
- Would hyperparameter tuning my single RF close some of the 0.03 gap, or is that only worth it when ensembling like the paper does?

---

## Day 8 — 7/10/26 (Day 16: Streamlit hello world)

### What I did today
Started Week 4. Installed Streamlit into the `amine-project` conda env (first install pulled an ancient 2022 version that crashed against the env's protobuf — forcing `streamlit>=1.40` fixed it; ended up with 1.58) and built my first app: `app/hello_streamlit.py`, ~30 lines. It loads my curated amines CSV, has a pKa slider that filters an interactive table, draws a one-line bar chart of k2, and yes, has a balloons button. Run it from the project root with `streamlit run app/hello_streamlit.py` and open http://localhost:8501.

### The one mental model that explains Streamlit
**The whole script re-runs top to bottom every time the user touches any widget.** There are no callbacks or HTML — a widget like `st.slider` is just a function that returns the current value as a normal Python variable, and the page is whatever the script prints/draws on its way down. `@st.cache_data` keeps the CSV from being re-read on every single interaction.

### One small thing I noticed
DGA silently disappears from the filtered table no matter the slider setting — because its pKa is the blank (NaN) I left in the CSV yesterday, and `NaN >= anything` is False in pandas. A tiny preview of why the app will need to handle missing data on purpose, not by accident.

### Questions I have
- When I add the trained Random Forest on Day 18, do I retrain it inside the app or load a saved model file? (Retraining on every rerun sounds wasteful — is that what `@st.cache_resource` is for?)
- How does Streamlit Cloud/Vercel run this if it needs my conda env with RDKit in it?

---

## Day 9 — 7/12/26 (Days 17–18: SMILES → drawing → prediction in the app)

### What I did today
Built the real app: `app/amine_playground.py`. Paste any SMILES → RDKit validates and draws it, shows formula + amine-class breakdown → the model predicts its CO2 capture rate → a chart compares it against MEA/DEA/MDEA/PZ, expressed as "×MDEA" so beating the benchmark means crossing the 1.0× line.

### The big engineering problem (and the honest solution)
My Week 3 model can't be used in the app! Its best feature — `pKa_b_pred` — comes from OPERA, an external QSAR program I can't run on molecules a user invents. So I built an app-specific pipeline (`app/features.py` + `app/build_model.py`): only features computable straight from SMILES with RDKit, plus Morgan fingerprint bits. I validated my descriptor code against the dataset (19/24 columns match to 6 decimal places; 5 differ because OPERA and RDKit define things like rotatable bonds slightly differently — fine, as long as I'm consistent). The honest cost, measured with pooled 5×5 CV:

| Feature set | Q² | MAE |
|---|---|---|
| RDKit descriptors only (24) | 0.322 | 0.167 |
| Morgan fingerprints only (512) | 0.288 | 0.175 |
| **descriptors + Morgan (536) — deployed** | **0.442** | **0.151** |
| (full 41 features incl. OPERA pKa, for reference) | 0.616 | 0.124 |

Losing pKa — the single most important feature from Day 14 — costs ~0.17 of Q². The app says so in an expander instead of hiding it.

### The discovery that changes the app's design
**All 124 training molecules are tertiary amines.** I checked with RDKit. So predictions for MEA (primary), DEA (secondary), and PZ (cyclic diamine) are extrapolations — and it shows: the model predicts AEEA is *slower* than MDEA, when in reality it's thousands of times faster (my curated CSV: k2 25,000 vs 3 L/mol/s). The model isn't broken — it has literally never seen a molecule that forms carbamates. The app now (a) warns when your molecule has primary/secondary amine groups, and (b) draws extrapolated benchmark bars hollow/hatched. This is the Day 19 applicability-domain lesson arriving a day early.

### Questions I have
- Could I recover some of the lost pKa signal by training a small "pKa estimator" on measured pKa values, or is stacking predictions on predictions asking for trouble?
- For the Day 19 AD check, should "in domain" mean the paper's bounding-box test, or is my simpler "is it a tertiary amine?" check actually the more important gate for this dataset?
- The 1.0×-line chart implies MDEA-relative ratios are trustworthy even when both predictions are extrapolated — should the app refuse to show ratios for out-of-domain molecules instead of just hatching them?

ask claude to draw moelcules, grab more data (moelcules) from open source and add to the model, KRR model, active learning, ani model

---

## Day 10 — 7/14/26 (Days 19–21: uncertainty, applicability domain, screening, GitHub)

### Uncertainty quantification (added to the app)
Every prediction now shows a **± band** = the standard deviation of the Random Forest's 100 trees. When the trees agree, trust it; when they scatter, don't. The big lesson: there are **two different error numbers**. MAE (0.15) is the model's *average* accuracy, the same for every prediction. The ± band is per-molecule. I tested whether tree-spread detects out-of-domain molecules — it *trends* right (MDEA 0.09 → benzylamine 0.24) but it's **noisy and unreliable** (in-domain DEAE 0.18 > out-of-domain MEA 0.16), so a tight band does NOT prove a molecule is safe. Kept it as a rough gauge and said so.

### Day 19 — Applicability domain (`app/ad.py`)
A model is only trustworthy on molecules like the ones it trained on. I built a **bounding-box** check (the paper's method): for each of 24 descriptors, is the molecule's value inside the min–max range of the 124 training molecules? Combined with a **structural gate** (training set is 100% tertiary amines). The app now gives a clear verdict — ✅ in domain / ⚠️ borderline (and lists which properties are out of range) / 🚫 out of domain. This directly answers a Week-4 rubric item ("is this molecule in the applicability domain?").

### The "500+ molecules" question — answered honestly
I wanted 500+ molecules for the model. Turns out the honest answer is **you can't add them as training data**: my target `CompRate_ylog` is *computed* by the paper's molecular-dynamics pipeline, which I can't run — and mixing in experimental rate constants (different scale) would break the model. BUT the repo already ships thousands of *unlabeled* candidate molecules in `screening/`. So I built **`candidate_library.csv`: 945 real amines, each scored by the model** (predicted rate + uncertainty + domain status). That's a legitimate 500+ molecule dataset used the right way — for *screening*, not fake training rows. **422 are predicted to beat MDEA; 210 of those are in-domain.** Top hit: hydroxyethyl-morpholine at ~3.2× MDEA.

> **Correction, added later (see Day 23):** these specific numbers and the "top hit" molecule
> turned out to be backwards — `CompRate_ylog` is on a *lower-is-faster* scale, and the sort was
> descending. Left here unedited as the honest record of what I believed at the time; Day 23
> explains the bug and the fix.

### Day 20 — Polished app: two tabs
Refactored `amine_playground.py` into **🔬 Test a molecule** and **🏆 Screening leaderboard** (sortable table, in-domain filter, ×MDEA slider, drawings of the top 3). Had to convert the old `st.stop()` flow into functions with `return`, because `st.stop()` would have killed both tabs.

### Day 21 — GitHub-ready
Git wasn't installed, so I added it via conda. Created `README.md` (runs-from-scratch instructions), a curated `environment.yml`, and a `.gitignore` that keeps the 200 MB of screening CSVs and the rebuildable `model.pkl` out of the repo. First commit: 293 files, `227e5d8`. **Still to do: push to GitHub** — that needs my own GitHub account (create an empty repo, then `git remote add origin ... && git push`).

### What I learned
- **Model uncertainty ≠ out-of-domain.** Trees disagreeing and "never seen this kind of molecule" are related but different; I need both checks.
- **Screening is not the same as training.** Predicting on unlabeled molecules to find leads is completely valid; adding them to training with guessed labels would be data leakage.
- A `.gitignore` is a real design decision — what's *source* (keep) vs what's *generated* (rebuild).

### Questions I have
- Active learning (next time): can I use the uncertainty on the 945 candidates to pick which ones would be most valuable to simulate next?
- Should the leaderboard also rank by regeneration energy (`dG_MD_ylog`), not just capture rate? A fast amine that's expensive to regenerate isn't actually a win.
- How do I deploy this? Streamlit needs a live Python server, but the syllabus says Vercel (serverless) — is Streamlit Community Cloud the realistic path?

---

## Day 11 — 7/16/26 (Day 22: deployment prep)

### What I did today
Made the app deployable on **Streamlit Community Cloud** (not Vercel — Vercel is serverless and Streamlit needs a live Python server, so it doesn't fit). Two real problems the cloud exposes that don't show up locally:

1. **The cloud has no conda and no `model.pkl`.** My `model.pkl` is gitignored (it's a generated file), so a fresh clone wouldn't have it. Fix: I made `load_model()` **rebuild the model on first run** if the pickle is missing — it trains from the committed training CSV in a few seconds and caches it. I tested this for real: deleted `model.pkl`, ran the app, and it rebuilt itself and gave the identical MDEA prediction (−0.379). To make that clean I refactored `build_model.py` so the training logic is an importable function (`train_deployable_bundle()`), not just a script.
2. **The cloud installs with pip, not conda.** Added a `requirements.txt` (pip packages incl. `rdkit`, which is pip-installable now) alongside the conda `environment.yml`. Version *floors* not exact pins, so pip can resolve against whatever Python the cloud runs — and because the model is rebuilt on the cloud, there's no pickle-version-mismatch risk.

### What I learned
- **"Works on my machine" ≠ "works on deploy."** The two bugs (no pickle, no conda) were invisible locally — I only caught them by thinking about what the cloud actually clones and runs. Testing the fresh-deploy path by deleting `model.pkl` was the key move.
- **Generated files shouldn't be in git, but the app must survive without them.** Rebuild-if-missing is a cleaner answer than committing a binary pickle that could break across library versions.

### Still to do (needs my accounts, not code)
- Push the repo to GitHub (public).
- Connect it at share.streamlit.io → point at `app/amine_playground.py` → deploy.

### Questions I have
- The first page load on the cloud will be slow while it trains the model — is caching it with `@st.cache_resource` enough, or will the cloud restart the container often and retrain each time?
- Should I pin exact versions eventually for a reproducible deploy, or are floors fine for a class project?

---

## Day 11 (cont.) — Molecule builder (the "playground" feature)

### What I did
Added a **🧬 Build a molecule** tab — a real 2D drawing canvas where you sketch an amine atom-by-atom (or start from a template) and the model reacts live. Used the `streamlit-ketcher` component: it embeds a proper chemical sketcher and hands back a SMILES string, which flows straight into my existing predict → applicability-domain → comparison pipeline. To reuse that pipeline in two places (typed SMILES *and* drawn SMILES), I refactored the analysis into one shared function `render_prediction_for(smiles)`. App is now 3 tabs: Test / Build / Leaderboard.

### What I learned
- **A drawing UI is just another way to make a SMILES string.** The sketcher doesn't touch the model at all — it produces text, and everything downstream is code I already had. That's why the refactor into a shared function mattered: draw or type, same pipeline.
- **Optional dependencies should fail soft.** I import the sketcher in a `try/except` and set a `HAS_KETCHER` flag, so if the component ever isn't installed the app still runs and the tab shows an install hint instead of crashing.
- Added `streamlit-ketcher` to both `requirements.txt` (pip) and `environment.yml` (as a `pip:` sub-section, since it's not on conda-forge).

### Honest note about the "Streamlit link"
There still isn't a public link — the app only runs locally on my computer (http://localhost:8501). Getting a shareable link needs *me* to push the repo to GitHub and connect it at share.streamlit.io; Claude can't do that part because it needs my accounts.

### Questions I have
- The ketcher canvas is a JavaScript component — will it work the same once deployed to Streamlit Cloud, or are there extra steps for custom components?
- Should the builder warn *while you draw* (e.g. "that's a primary amine, out of domain") instead of only after you click Apply?

---

## Day 11 (cont.) — 3D molecule viewer

### What I did
Added a **🧊 View in 3D** toggle (in both the Test and Build tabs). RDKit computes a 3D shape of the molecule — `AddHs` → `EmbedMolecule` (ETKDG) → force-field optimize (MMFF, UFF fallback) → a conformer — and `py3Dmol` renders it as an interactive, auto-spinning ball-and-stick model you can rotate and zoom. New module `app/viz3d.py`.

### The distinction I had to get right
**2D is input, 3D is output.** You still *draw* in 2D (drawing in true 3D would be huge work and pointless). The 3D is just a nicer *view* of whatever you built. And the 3D shape is a **computed low-energy conformer** — a force-field guess of how the molecule folds up, not an experimentally measured structure. Said so in a caption.

### A real bug the test caught
MDEA is the default molecule in *both* the Test and Build tabs, and both tabs render every rerun. My 3D toggle used `key=f"3d_{smiles}"` — so the same molecule in two tabs made **two widgets with the same key**, which Streamlit refuses (`StreamlitDuplicateElementKey`). Fix: pass a `key_prefix` ("test" / "build") into the shared function so each tab's widgets are unique. I'd never have caught this by only clicking around one tab — the automated app-test surfaced it.

### What I learned
- **Widget keys must be globally unique, and tabs don't isolate them.** All tabs execute on every run, so a key that's unique *within* a tab can still collide *across* tabs.
- Cleaned up a `use_container_width` deprecation (Streamlit wants `width="stretch"` now).
- Also learned the hard way: **leftover `streamlit run` processes pile up and squat on port 8501**, so the browser can show stale code. Always kill old servers before launching a new one.

### Questions I have
- The 3D viewer loads 3Dmol.js from a CDN — will that work on Streamlit Cloud, or should I bundle it for a fully offline app?
- Could I show the CO2 molecule *approaching* the amine's nitrogen in 3D, to explain the capture reaction visually? (syllabus idea: "how an amine grabs CO2")