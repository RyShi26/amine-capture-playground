Project snapshot. Power plants and factories release carbon dioxide (CO2), a greenhouse gas. One mature capture method is amine scrubbing: a liquid amine solvent chemically grabs CO2, then is heated to release it and be reused. The design challenge is a trade-off: capture CO2 fast but avoid high regeneration energy. This project turns that challenge into a data-and-machine-learning game with real molecules.
Question. Can we learn from known amines, predict which structures are promising, and build a fun molecule playground that compares candidates against N-methyldiethanolamine (MDEA), a common industrial benchmark?
Learning objectives
Think like a chemist: represent molecules with SMILES strings, name, structures, and fingerprints (i.e., descriptors).
Curate a trustworthy dataset: every number should have a source.
Use Python, pandas, RDKit, and scikit-learn inside VS Code with Claude Code as a coding tutor/assistant.
Train and evaluate machine learning (regression or classification) models without data leakage; report R2, mean absolute error (MAE), cross-validation, and limitations.
Build an app where a user can paste SMILES or draw a molecule, see the structure, prediction, uncertainty/limits, and even edit the molecule to gain intuition of chemical bonding.
Learn how to deploy the site through Vercel for free.
Starter data
https://github.com/AxelRolov/CO2_chemical_solvents
Deliverables
A GitHub repository that runs from scratch: environment file, scripts/notebooks, data, and clear README.
A curated dataset: starter rows plus new literature/public-source rows, with source DOI/URL, location, units, and notes, if any.
A Jupyter notebook: data → visualization → model → screening → conclusions.
An app “Amine Capture Playground” that lets a user paste/draw a SMILES string and compare predicted performance to MEA, DEA, MDEA, and PZ, and gain chemical intuition.
A final 10-minute talk: understandable to a smart friend who has never heard of amines.
Evaluation metrics and rubric
Dimension
How it is evaluated
Curiosity & ownership
Asks questions; keeps a learning log; tries different ideas.
Data quality
Rows are traceable; units/conditions are well documented; include all common named amines.
Chemical intuition
Can explain primary, secondary, tertiary, cyclic, and sterically hindered amines in plain English.
ML rigor
Uses train/test split, cross-validation, R2 and MAE for regression, or accuracy/F1/AUROC for classification; explains overfitting and data leakage.
Screening logic
Shortlist is not just “top predicted number”; it includes structure checks, comparison to MDEA, and caveats.
Communication/fun
App is easy to use, visually engaging, and helps the user build intuition rather than just showing a table.


Expectation
Standard
Time
Schedule on your own, with weekly check-in on Zoom.
Tools
VS Code, Claude Code, Python, Miniconda, RDKit, pandas, scikit-learn, matplotlib, Jupyter, Git/GitHub.
Budget
Claude Code subscription (start with Free tier, and switch to Pro, $20/month). API budget available (if needed). Use Vercel free tier to deploy your site. 


Some ideas for your reference in building the app
Build a “molecule leaderboard”: fastest predicted capture, lowest regeneration penalty, and most surprising structure.
Create a “design-space map” where clicking a molecule shows its drawing, class, predicted score, and source evidence.
Try a “beat MDEA” challenge: design or find three candidates, then argue which one is most believable and why.
Add one small visual explanation: how an amine grabs CO2, why pKa matters, or why similar-looking molecules can behave differently.
Do techno-economic analysis of this technology.

