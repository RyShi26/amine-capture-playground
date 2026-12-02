# Machine Learning–Guided Screening of Amine Solvents for CO2 Capture

**Ryan Shi**
Mentor: Dr. Hongliang Xin, Virginia Tech

---

## Abstract

Amine scrubbing is the industry-standard technology for capturing CO2 from power-plant and
industrial flue gas, but it faces a structural trade-off: amines that capture CO2 quickly tend
to bind it strongly, which makes them expensive to regenerate. This project asks whether a
machine learning model trained on a small set of molecular-dynamics-simulated amines can (1)
predict CO2 capture rate directly from a molecule's structure, (2) flag when a prediction is
leaving the chemistry it was trained on, and (3) screen a large set of candidate molecules for
ones that may outperform the industrial benchmark MDEA, while being explicit about which
"hits" are genuine and which are statistical artifacts. Using a Random Forest trained on 124
tertiary amines from Rolov et al. (2022), a deployable model restricted to features computable
from a molecule's structure alone reaches Q² ≈ 0.44 (MAE ≈ 0.15 log units), versus Q² ≈ 0.65
for a model with access to external predicted pKa. Applying this model to 945 unlabeled
candidate structures and filtering for novelty, applicability domain, and uncertainty narrows an
initial 522 "predicted winners" down to 89 robust candidates, the best of which is predicted to
capture CO2 at 2.3× the rate of MDEA. The project is implemented as an interactive web
application (the "Amine Capture Playground") that lets a user test or draw any amine and see
its predicted performance, uncertainty, and trustworthiness in real time.

---

## 1. Background

Post-combustion carbon capture using aqueous amine solvents works by circulating a liquid
amine through flue gas, where it chemically binds CO2, then heating that liquid to release the
CO2 (as a concentrated stream for storage or use) and regenerate the amine for reuse. The
central engineering tension is that **capture speed and regeneration cost are coupled**: an
amine basic enough to grab CO2 quickly also tends to hold onto it tightly, so driving the CO2
back off takes more energy. Industrial practice has mostly settled on a small handful of amines
(MEA, DEA, MDEA, piperazine) that balance this trade-off reasonably well, each with known
drawbacks — MEA is fast but corrosive and costly to regenerate; MDEA is cheap to regenerate but
slow. The question this project explores is whether a data-driven model can search a much
larger space of candidate molecular structures for amines that beat this trade-off, faster than
running new molecular simulations or experiments on every candidate.

This project builds on the dataset, simulation methodology, and modeling approach of
**Rolov et al., "Design of new chemical solvents for CO2 absorption using molecular simulations
and machine learning,"** *Communications Chemistry* (2022), DOI:
[10.1038/s42004-022-00654-y](https://doi.org/10.1038/s42004-022-00654-y), which computed CO2
absorption rate and regeneration free energy for a set of tertiary amines using molecular
dynamics, then trained ensemble models to predict those quantities from molecular descriptors.
This project reproduces that modeling pipeline, adapts it into a model that works on
**arbitrary user-specified molecules** (not just the original descriptor set), and uses it to run
and report a transparent, filtered screening study.

---

## 2. Data

### 2.1 Simulated training set

The primary dataset is 124 tertiary amine molecules, each described by 44 molecular descriptors
(from RDKit and the EPA's OPERA QSAR suite) and two molecular-dynamics-derived targets:

- `CompRate_ylog` — CO2 capture rate, on the scale `-log10(R_MD)` (**lower value = faster
  capture** — see §4.1).
- `dG_MD_ylog` — regeneration free energy, on the scale `-log10(-ΔG_MD)` (**lower value =
  stronger binding = more costly to regenerate**).

These targets cannot be computed outside the original authors' molecular dynamics pipeline, so
**no additional labeled molecules can be added to this training set** — it is fixed at 124
molecules for any model trained directly on these targets.

### 2.2 Curated literature benchmark set

To ground the project in real, named industrial amines (rather than only the simulated set), a
10-molecule reference table (`CO2_chemical_solvents/data/curated_amines.csv`) was hand-compiled
from literature sources, each row carrying a DOI. It records amine class, measured basicity
(pKa), and measured second-order rate constants (k₂) for amines including MEA, DEA, MDEA, and
piperazine, e.g. Rochelle, G. T., "Amine Scrubbing for CO2 Capture," *Science* 325, 1652–1654
(2009), DOI: [10.1126/science.1176731](https://doi.org/10.1126/science.1176731). This set is
used for sanity-checking the model's benchmark comparisons, not for training.

### 2.3 Screening candidate set

The source repository also includes 945 unlabeled candidate tertiary-amine structures (real
molecules the original study generated but never simulated). These have no ground-truth target,
so they cannot be used for training — they are used purely as the pool the trained model
screens for promising candidates (§5).

---

## 3. Exploratory Data Analysis

The 124-molecule training set is complete (no missing values, no duplicate structures).
`CompRate_ylog` spans −0.84 to +0.19 (mean −0.39); `dG_MD_ylog` is far more tightly distributed,
spanning only −1.85 to −1.58. The two targets are strongly correlated (**r = 0.96**) — within
this family of molecules, faster capture and stronger binding (higher regeneration cost) move
together almost in lockstep, which is the data-level signature of the speed/regeneration
trade-off described in §1.

Predicted basicity (`pKa_b_pred`) correlates with `CompRate_ylog` at **r = −0.77**, the
strongest single correlation with capture rate in the dataset. Read naively this looks
backwards — more basic amines correlating with a *lower* raw rate score — but it is not: because
`CompRate_ylog` is defined as `-log10(rate)` (§4.1), a lower value is a *faster* rate. The
correct reading is that **more basic amines capture CO2 faster**, which is exactly what is
expected for an acid–base-driven reaction. (An earlier stage of this project, before the sign
convention had been carefully checked against the source paper's own code, misread this
correlation as evidence of a mechanism change at high pKa — a reminder that a sign convention
left undocumented can be reverse-engineered as false chemistry. See §6 for how this was caught.)

No training molecules were removed as outliers; an IQR check flagged a handful of unusually fast
or slow molecules, but since they are the data's actual simulation outputs rather than data-entry
errors, removing them would have thrown away the most chemically interesting cases without
justification.

---

## 4. Modeling

### 4.1 The sign convention

Both targets are reported on the source paper's `-log10(...)` scale, meaning **lower is better**
on both: lower `CompRate_ylog` is faster capture, lower `dG_MD_ylog` is stronger (more costly)
binding. This was confirmed three independent ways: (1) the source repository's own screening
notebook takes the antilog as `10**(-x)`; (2) the paper's methods text states the transform
explicitly; (3) ordering four tertiary amines by literature-known relative speed (TEA < MDEA <
DMEA < DEEA) produces a monotonically *decreasing* `CompRate_ylog`, confirming the direction.
This convention is centralized in one module (`app/units.py`) with the evidence and a doctested
helper function, specifically so every downstream comparison — the app, the screening script —
reads the same direction.

### 4.2 Replicating the paper's model

As a validation step, a Random Forest regressor was trained on the full 41-descriptor feature
set (including the OPERA-predicted pKa) and evaluated with the paper's own protocol: 5-fold
cross-validation repeated 5 times, pooling all out-of-fold predictions within a repeat before
computing R² (the paper calls this pooled statistic **Q²**). This matters methodologically: a
naive "train and test on the same data" evaluation gives a meaningless R² = 0.95; an honest
single 80/20 split gives test R² = 0.74, which *looks* like the real number but turns out to be
an optimistic single draw; only the repeated, pooled cross-validation protocol gives a stable
estimate (std ≈ 0.02 instead of ≈ 0.11 for a single 5-fold run).

| Protocol | Q² (R²) | MAE |
|---|---|---|
| Fit and evaluate on the same data (invalid) | 0.95 | 0.044 |
| Single 80/20 held-out split | 0.74 | 0.13 |
| Plain 5-fold CV (per-fold R², averaged) | 0.56 (std 0.11) | 0.125 |
| **5×5 repeated CV, pooled (paper's protocol)** | **0.616 (std 0.02)** | **0.124** |
| Paper's tuned RF+XGBoost ensemble, ~30 descriptor sets | 0.646 (std 0.01) | 0.12 |

A single, untuned Random Forest with default hyperparameters reaches within 0.03 Q² of the
paper's considerably more elaborate ensemble — with only 124 molecules, the data is the binding
constraint, not the modeling technique.

Feature importance (impurity-based, confirmed by permutation importance on held-out data) is
dominated by basicity: `pKa_b_pred` and two rescaled versions of it together account for ~64% of
the model's impurity-based importance, and shuffling `pKa_b_pred` alone drops test R² by ~0.22.
This is chemically sensible — CO2 capture by a tertiary amine is fundamentally an acid–base
reaction, so the amine's basicity should be, and is, the dominant predictor.

### 4.3 A deployable model

The model above cannot be used to score a molecule a user invents on the spot, because
`pKa_b_pred` (and several other top features) come from OPERA, external QSAR software not run as
part of this project. The deployed model instead uses only features computable directly from a
SMILES string: 24 RDKit descriptors (replicated to match the original dataset's definitions,
validated column-by-column) plus a 512-bit Morgan structural fingerprint.

| Feature set | Q² (5×5 pooled CV) | MAE |
|---|---|---|
| RDKit descriptors only (24) | 0.322 | 0.167 |
| Morgan fingerprint only (512 bits) | 0.288 | 0.175 |
| **Descriptors + fingerprint (deployed model)** | **0.442** | **0.151** |

Dropping the pKa feature costs roughly 0.17–0.2 of Q² relative to §4.2 — the price paid for a
model that works on any molecule a user can draw, not only the original descriptor table.

### 4.4 Applicability domain

A prediction is only trustworthy on chemistry resembling what the model trained on. Two checks
are applied to every molecule: (1) a **bounding-box** check — is each of the 24 descriptors
inside the min–max range spanned by the 124 training molecules; and (2) a **structural gate** —
every training molecule is a tertiary amine (nitrogen bonded to three carbons, no N–H), so a
primary or secondary amine is flagged out-of-domain regardless of the box check, since those
react with CO2 by a different mechanism (direct carbamate formation) than tertiary amines
(base-catalyzed hydration). A molecule passing both checks is labeled in-domain; failing only the
box check is labeled borderline/extrapolated; failing the structural gate is out-of-domain.

Per-molecule uncertainty is reported as the standard deviation across the Random Forest's 100
trees' individual predictions. This is a rough, uncalibrated signal (it trends with but does not
reliably detect out-of-domain molecules), reported alongside — not instead of — the applicability
domain verdict.

---

## 5. Screening Study

The trained deployable model (§4.3) was applied to the 945 unlabeled candidate structures from
the source study's screening set, restricted to the tertiary-amine family the model was trained
on. A naive "rank by predicted value" leaderboard is not a trustworthy result on its own, for two
reasons specific to this setting: **124 of the 945 candidates are the exact molecules the model
trained on** (a high score there is the model reciting a memorized answer, not a prediction), and
each prediction carries real uncertainty, so some apparent "wins" over MDEA are within the
model's noise. The screening pipeline (`app/screen_candidates.py`) applies four filters in
sequence:

| Filter | Candidates remaining |
|---|---|
| Scored | 945 |
| Predicted faster than MDEA | 522 |
| … and not a training molecule | 453 |
| … and inside the applicability domain | 295 |
| … and still faster even at the pessimistic end of its uncertainty band | **89** |

The top surviving candidate, SMILES `OCCCN1CCCCC1CO` (a hydroxymethyl-substituted piperidine
with an N-hydroxyethyl group), is predicted at **2.26× MDEA's rate** on average, and still
**1.63× MDEA** even under the pessimistic (one-standard-deviation-slower) assumption.

Because capture rate and regeneration cost are tightly coupled (§3), a second Random Forest was
trained on `dG_MD_ylog` to let the 89 survivors be re-ranked by *speed relative to binding
strength* — how much faster a candidate is than a line fit to the training set's
speed-vs-binding-strength relationship predicts for a molecule that binds CO2 as tightly as it
does — rather than by raw predicted speed alone. This produces a different, arguably more
defensible shortlist: a molecule that is merely fast is less interesting than one that is fast
*for how weakly it binds CO2*, since the latter also implies a cheaper regeneration step.

All of these results are **predictions, not measurements**. They identify molecules worth
prioritizing for the next round of molecular simulation or synthesis, not molecules that are
confirmed to outperform MDEA.

---

## 6. The Interactive Application

The modeling and screening pipeline is wrapped in a Streamlit web application, the
**Amine Capture Playground**, with three views:

1. **Test a molecule** — enter or paste a SMILES string; the app draws the structure, predicts
   its capture rate with an uncertainty band, checks it against the applicability domain, and
   plots it against the MEA/DEA/MDEA/piperazine benchmarks.
2. **Build a molecule** — the same pipeline driven by a 2D structure-drawing canvas instead of
   typed SMILES, so a user can construct a molecule atom-by-atom.
3. **Screening leaderboard** — an interactive, filterable view of the 945-candidate screening
   study from §5, including the novelty and applicability-domain filters.

A secondary purpose of building an interactive tool, rather than only a static analysis, was to
stress-test the pipeline against inputs a notebook never has to handle — arbitrary user-drawn
molecules, edge cases like molecules with no nitrogen, and repeated interaction in a single
session. That process surfaced two genuine bugs worth recording:

- **The sign-convention bug (§4.1):** before it was pinned down and centralized in
  `app/units.py`, the screening leaderboard sorted candidates by `CompRate_ylog` in the
  intuitive-but-wrong direction (descending), which silently inverted the leaderboard —
  presenting the *slowest* candidates in the screening set as the top hits, and reporting
  "faster than MDEA" ratios that were actually the reciprocal. This was caught by cross-checking
  against known relative rates of real amines, not by code inspection alone — a reminder that a
  model producing *plausible-looking* numbers is not the same as a model producing *correct*
  ones.
- **The memorization bug (§5):** the screening leaderboard initially had no mechanism to exclude
  the 124 training molecules from the 945-candidate screening set, so a "top discovery" could
  simply be a molecule the model had memorized the answer for. This is now an explicit,
  default-on filter.

Both are now covered by the filtering pipeline described above and are unlikely to silently
recur, since the sign convention lives in one documented, doctested module rather than being
re-derived at each call site.

---

## 7. Limitations

- **The training set cannot grow.** Both targets are molecular-dynamics simulation outputs from
  the source study's own compute pipeline, which this project cannot run; mixing in
  experimentally measured rate constants (a different scale, measured differently) would not be
  a valid substitute. The training set is fixed at 124 molecules.
- **The deployable model trades accuracy for generality.** Dropping the OPERA pKa feature (§4.3)
  costs roughly 0.17–0.2 of Q² relative to the full-feature model, in exchange for being usable
  on any molecule, not only ones with pre-computed OPERA descriptors.
- **"Novel" means "not in the training set," not "chemically unprecedented."** The 945 screening
  candidates come from the same source study's structure-generation process, so they are closely
  related in chemical space to the training molecules, not an independent, unrelated set of
  structures.
- **Per-molecule uncertainty is a rough signal, not a calibrated interval.** Tree-to-tree
  disagreement trends with distance from the training data but does not reliably substitute for
  the applicability-domain check.
- **Every screening result is a lead, not a verified outcome.** None of the candidate molecules
  in §5 have been simulated or synthesized as part of this project; the screening pipeline's
  purpose is to prioritize which candidates would be worth that next, more expensive step.

---

## 8. Conclusion and Future Work

This project shows that a Random Forest trained on a modest (124-molecule) simulated dataset can
recover most of a considerably more elaborate published model's accuracy, that restricting to
structure-only features makes the model usable interactively at a known and documented accuracy
cost, and that a transparent, multi-filter screening pipeline can turn a large unlabeled
candidate set into a short, defensible list of molecules worth further study — in this case, 89
candidates, the best of which is predicted to outperform MDEA by more than 2×. It also
demonstrates, concretely, why evaluation methodology (pooled vs. per-fold cross-validation),
explicit sign conventions, and novelty filtering are not optional rigor but load-bearing parts of
getting a correct answer.

Natural next steps: (1) **active learning** — use the per-molecule uncertainty estimates to
choose which of the 89 shortlisted candidates would be most informative to actually simulate
next, rather than simulating all of them; (2) **experimental or simulation confirmation** of the
top candidate(s) identified in §5; (3) broadening the training set to secondary and primary
amines, which would require new labeled data and a revised applicability-domain model, since the
current model and domain check are specific to tertiary amines.

---

## References

1. Rolov, A. et al. Design of new chemical solvents for CO2 absorption using molecular
   simulations and machine learning. *Commun. Chem.* **5**, 128 (2022).
   https://doi.org/10.1038/s42004-022-00654-y
2. Rochelle, G. T. Amine Scrubbing for CO2 Capture. *Science* **325**, 1652–1654 (2009).
   https://doi.org/10.1126/science.1176731
3. RDKit: Open-source cheminformatics software. https://www.rdkit.org
4. Pedregosa, F. et al. Scikit-learn: Machine Learning in Python. *JMLR* **12**, 2825–2830
   (2011).
