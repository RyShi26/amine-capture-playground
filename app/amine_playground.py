# Amine Capture Playground 
#
# Tab 1 "Test a molecule": paste a SMILES -> draw it -> predict its CO2 capture
#   rate with an uncertainty band and an applicability-domain check, compared to
#   the industrial benchmarks MEA / DEA / MDEA / PZ.
# Tab 2 "Screening leaderboard": 945 candidate amines scored by the model,
#   ranked for the ones predicted to beat MDEA (honest screening — these are
#   predictions on real unlabeled structures, not training data).
#
# Run from the project root with:  streamlit run app/amine_playground.py

import pickle
import sys
from pathlib import Path

import streamlit as st

# A Streamlit script needs Streamlit's server — `python this_file.py` won't render anything.
if not st.runtime.exists():
    sys.exit(
        "\nThis is a Streamlit app, so don't run it with `python` (or VS Code's Run button).\n"
        "From the project root, run:\n\n"
        "    streamlit run app/amine_playground.py\n"
    )

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit.components.v1 as components
from rdkit.Chem import Draw, rdMolDescriptors

sys.path.insert(0, str(Path(__file__).parent))
from features import featurize, mol_from_smiles
from ad import check_domain, amine_class_counts
from viz3d import mol_to_3d_html
from units import rate_ratio, YLOG_LABEL

# The molecule sketcher is an optional component — the app still works without it.
try:
    from streamlit_ketcher import st_ketcher
    HAS_KETCHER = True
except Exception:
    HAS_KETCHER = False

st.set_page_config(page_title="Amine Capture Playground", page_icon="🧪")

APP_DIR = Path(__file__).parent

BENCHMARKS = {"MEA": "NCCO", "DEA": "OCCNCCO", "MDEA": "CN(CCO)CCO", "PZ": "C1CNCCN1"}
EXAMPLES = {
    "— pick an example —": "",
    "MDEA (the benchmark)": "CN(CCO)CCO",
    "DEAE (fast tertiary amine)": "CCN(CC)CCO",
    "AEEA (diamine candidate)": "NCCNCCO",
    "AMP (hindered primary)": "CC(C)(N)CO",
    "Top screening hit (hydroxymethyl-piperidine)": "OCCCN1CCCCC1CO",
    "Hydroxyethyl-morpholine (weak base, slow)": "OCCN1CCOCC1",
}


@st.cache_resource
def load_model():
    # On a fresh deploy (e.g. Streamlit Cloud) the pickle isn't in the repo — the
    # app rebuilds it once from the committed training CSV. Locally it just loads.
    path = APP_DIR / "model.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    from build_model import train_deployable_bundle
    with st.spinner("First run: training the model (a few seconds)…"):
        return train_deployable_bundle(save=True)


@st.cache_data
def load_candidates():
    path = APP_DIR / "candidate_library.csv"
    return pd.read_csv(path) if path.exists() else None


bundle = load_model()


def predict_with_uncertainty(smi):
    """RF prediction + how much the trees disagree (1 std, log units) for one molecule."""
    x = featurize(smi).reshape(1, -1)
    per_tree = np.array([t.predict(x)[0] for t in bundle["model"].estimators_])
    return float(per_tree.mean()), float(per_tree.std())


# =====================================================================
#  Shared: given a SMILES, draw it and render the full prediction
# =====================================================================
def render_prediction_for(smiles, key_prefix="test"):
    """Draw the molecule, then show AD verdict + prediction + comparison chart.

    Used by both the 'Test a molecule' tab (SMILES typed) and the 'Build a
    molecule' tab (SMILES drawn). `key_prefix` keeps widget keys unique across
    tabs — the same molecule can appear in both at once."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        st.error(
            "RDKit couldn't parse that as a molecule. Check for typos — unclosed rings "
            "(`C1CC` without the closing `1`) and stray characters are the usual suspects."
        )
        return

    classes = amine_class_counts(mol)
    n_nitrogens = sum(classes.values())

    left, right = st.columns([1, 1])
    with left:
        show_3d = st.toggle("🧊 View in 3D", value=False, key=f"3d_{key_prefix}_{smiles}")
        if show_3d:
            html = mol_to_3d_html(mol)
            if html:
                components.html(html, height=380)
                st.caption("Drag to rotate · scroll to zoom. Shape is a computed low-energy conformer.")
            else:
                st.image(Draw.MolToImage(mol, size=(380, 300)), caption=f"`{smiles.strip()}`")
                st.caption("(Couldn't build a 3D shape for this one — showing 2D.)")
        else:
            st.image(Draw.MolToImage(mol, size=(380, 300)), caption=f"`{smiles.strip()}`")
    with right:
        st.markdown("**Molecule facts**")
        st.markdown(f"- Formula: **{rdMolDescriptors.CalcMolFormula(mol)}**")
        st.markdown(f"- Heavy atoms: **{mol.GetNumHeavyAtoms()}**")
        amine_bits = [f"{v} {k}" for k, v in classes.items() if v > 0]
        st.markdown(f"- Amine nitrogens: **{', '.join(amine_bits) if amine_bits else 'none!'}**")

    if n_nitrogens == 0:
        st.error("No amine nitrogen found — this model only makes sense for amines.")
        return

    st.divider()
    st.subheader("Predicted CO2 capture rate")

    pred, pred_std = predict_with_uncertainty(smiles)
    bench = {name: predict_with_uncertainty(s) for name, s in BENCHMARKS.items()}
    bench_preds = {name: m for name, (m, s) in bench.items()}

    # Day 19: applicability-domain verdict
    domain = check_domain(smiles, bundle["ad_ranges"])
    in_domain = domain["in_domain"]
    if domain["verdict"] == "in domain":
        st.success(f"✅ **In applicability domain** — {domain['reason']}")
    elif domain["verdict"] == "borderline":
        st.warning(f"⚠️ **Borderline (extrapolation):** {domain['reason']}")
        with st.expander(f"Which {domain['n_outside']} properties are out of range?"):
            for name, val, lo, hi in domain["outside"]:
                st.markdown(f"- `{name}` = {val:.2f}, but training molecules span {lo:.2f} – {hi:.2f}")
    else:
        st.error(f"🚫 **Out of applicability domain:** {domain['reason']}")

    vs_mdea = rate_ratio(pred, bench_preds["MDEA"])
    st.metric(
        label=YLOG_LABEL,
        value=f"{pred:.3f} ± {pred_std:.3f}",
        delta=f"≈{vs_mdea:.1f}× MDEA" if vs_mdea >= 1 else f"≈{1/vs_mdea:.1f}× slower than MDEA",
    )
    st.caption(
        f"The ± is how much the model's {len(bundle['model'].estimators_)} trees disagree "
        f"(≈ a factor of {10**pred_std:.1f}× either way). Bigger spread = shakier prediction. "
        "This is a rough gauge, *not* a calibrated interval — and a tight band does **not** "
        "guarantee the molecule is in the model's comfort zone (that's the domain check above)."
    )

    _comparison_chart(pred, pred_std, bench, bench_preds, in_domain)

    with st.expander("How much should you trust this model?"):
        st.markdown(
            f"""
- Trained on **{bundle['n_train']} tertiary amines** using **{bundle['variant']}** —
  only features computable directly from the SMILES string.
- Honest performance (5×5 cross-validation, pooled): **Q² = {bundle['cv_q2_mean']:.2f}**,
  **MAE = {bundle['cv_mae']:.2f}** log units (a typical prediction is off by a factor of
  ~{10**bundle['cv_mae']:.1f}× in rate).
- The paper's full model reaches Q² = 0.62–0.65, but it relies on OPERA-predicted pKa,
  which can't be computed for molecules you invent here. Losing pKa — the single most
  important feature — is what costs the accuracy. That's a trade-off, not a bug.

**Two different "error" numbers, and why both matter:**
- **MAE ({bundle['cv_mae']:.2f})** is the model's *average* error on held-out molecules —
  the same for every prediction.
- **The ± band** is how much the trees disagree about *this specific molecule* — a rough,
  uncalibrated flag for molecules the model is unsure about.
"""
        )


# =====================================================================
#  Tab 1 — test a molecule by typing / pasting a SMILES
# =====================================================================
def render_single_molecule():
    st.write(
        "Paste any amine's **SMILES string** — the app draws the molecule and predicts "
        "how fast it captures CO2 versus the industrial benchmarks."
    )
    example = st.selectbox("Try an example…", list(EXAMPLES.keys()))
    smiles = st.text_input("…or paste a SMILES string:", value=EXAMPLES[example])
    if not smiles.strip():
        st.info("Waiting for a SMILES string. Try `CN(CCO)CCO` — that's MDEA.")
        return
    render_prediction_for(smiles, key_prefix="test")


def _comparison_chart(pred, pred_std, bench, bench_preds, in_domain):
    """Horizontal bars: user's molecule vs benchmarks, relative to MDEA, with error bars."""
    names = ["Your molecule"] + list(bench_preds.keys())
    means = [pred] + list(bench_preds.values())
    stds = [pred_std] + [bench[n][1] for n in bench_preds]
    mdea_mean = bench_preds["MDEA"]
    # Lower ylog = faster, so the *high* end of a molecule's speed band comes from
    # its mean minus one std, not plus. See app/units.py.
    rel = [rate_ratio(m, mdea_mean) for m in means]
    rel_lo = [r - rate_ratio(m + s, mdea_mean) for r, m, s in zip(rel, means, stds)]
    rel_hi = [rate_ratio(m - s, mdea_mean) - r for r, m, s in zip(rel, means, stds)]
    trusted = [in_domain, False, False, True, False]  # MEA/DEA/PZ are non-tertiary → extrapolated

    order = np.argsort(rel)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i, idx in enumerate(order):
        is_user = names[idx] == "Your molecule"
        color = "#4878a8" if is_user else "#9aa5b1"
        ax.barh(i, rel[idx], height=0.55, color=color if trusted[idx] else "none",
                edgecolor=color, linewidth=1.5, hatch=None if trusted[idx] else "///")
        ax.errorbar(rel[idx], i, xerr=[[rel_lo[idx]], [rel_hi[idx]]], fmt="none",
                    ecolor="#333333", elinewidth=1, capsize=3)
        ax.text(rel[idx] + rel_hi[idx], i, f" {rel[idx]:.2f}×", va="center", fontsize=9)
    ax.axvline(1.0, color="#666666", linewidth=1, linestyle="--")
    ax.text(1.0, len(order) - 0.25, " MDEA = 1.0×", fontsize=8, color="#666666")
    ax.set_yticks(range(len(order)), [names[i] for i in order])
    ax.set_xlim(0, max(r + h for r, h in zip(rel, rel_hi)) * 1.15)
    ax.set_xlabel("Predicted CO2 capture rate, relative to MDEA (longer = faster)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    st.caption(
        "Whiskers = model uncertainty (how much the trees disagree). "
        "Hatched bars = molecule type not in the training data (extrapolated, less trustworthy)."
    )


# =====================================================================
#  Tab 2 — screening leaderboard
# =====================================================================
def render_leaderboard():
    df = load_candidates()
    if df is None:
        st.warning(
            "No candidate library found. Build it first from the project root:\n\n"
            "    python app/build_candidate_library.py"
        )
        return

    st.write(
        "The model scored **945 candidate amines** from the paper's screening set. Most of "
        "them are genuinely new structures, but **124 are the same molecules the model trained "
        "on** — scoring well on those just means the model memorized their answer, not that it "
        "discovered anything. The filters below separate honest predictions from that. These "
        "are *predictions*, not measurements: the best next step would be to simulate the top "
        "hits to confirm them."
    )

    n_total = len(df)
    novel = ~df["is_training_molecule"]
    n_beat = int((df["vs_MDEA_x"] > 1).sum())
    n_beat_dom_novel = int(((df["vs_MDEA_x"] > 1) & df["in_domain"] & novel).sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Candidates scored", f"{n_total}")
    c2.metric("Predicted to beat MDEA", f"{n_beat}")
    c3.metric("…in-domain AND genuinely novel", f"{n_beat_dom_novel}")

    only_domain = st.checkbox("Show only in-applicability-domain candidates (recommended)", value=True)
    only_novel = st.checkbox(
        "Exclude training molecules (recommended — otherwise it's not a discovery)", value=True
    )
    min_x = st.slider("Minimum predicted speed vs MDEA (×)", 1.0, 3.0, 1.0, step=0.1)

    view = df.copy()
    if only_domain:
        view = view[view["in_domain"]]
    if only_novel:
        view = view[~view["is_training_molecule"]]
    view = view[view["vs_MDEA_x"] >= min_x].reset_index(drop=True)
    st.write(f"**{len(view)}** candidates match your filters.")

    st.dataframe(
        view[["std_smiles", "vs_MDEA_x", "uncertainty_std", "domain", "n_props_outside",
              "is_training_molecule"]]
        .rename(columns={
            "std_smiles": "SMILES", "vs_MDEA_x": "× MDEA",
            "uncertainty_std": "± (log units)", "n_props_outside": "props out of range",
            "is_training_molecule": "is a training molecule",
        }),
        width="stretch", height=320,
    )

    st.subheader("Top 3 candidates")
    top3 = view.head(3)
    cols = st.columns(3)
    for col, (_, r) in zip(cols, top3.iterrows()):
        mol = mol_from_smiles(r["std_smiles"])
        with col:
            if mol is not None:
                st.image(Draw.MolToImage(mol, size=(220, 180)))
            st.markdown(f"**{r['vs_MDEA_x']:.2f}× MDEA**  ·  ±{r['uncertainty_std']:.2f}")
            st.caption(f"`{r['std_smiles']}`")

    st.caption(
        "⚠️ Screening logic, not a verdict: a high predicted number is a *lead*, not proof. "
        "A real shortlist also weighs regeneration energy, stability, and cost — and confirms "
        "the top hits with simulation or experiment."
    )


# =====================================================================
#  Tab 3 — build a molecule on a drawing canvas
# =====================================================================
STARTER_MOLECULES = {
    "MDEA (the benchmark)": "CN(CCO)CCO",
    "Blank canvas": "",
    "Triethylamine (start simple)": "CCN(CC)CC",
    "Top screening hit": "OCCCN1CCCCC1CO",
}


def render_builder():
    st.write(
        "**Draw your own amine** and watch the model react. Use the canvas below — add atoms "
        "and bonds, or start from a template and modify it. When you're happy, click **Apply** "
        "and the app predicts its CO2 capture rate just like a real molecule."
    )

    if not HAS_KETCHER:
        st.error(
            "The drawing component isn't installed. Install it with:\n\n"
            "    pip install streamlit-ketcher\n\nThen restart the app."
        )
        return

    st.caption(
        "💡 Tip: real training molecules are all **tertiary** amines — a nitrogen bonded to "
        "three carbons and no H. Try building one and see if it lands *in the applicability "
        "domain*. Add an –OH group (hydroxyl) and watch the prediction move."
    )
    template_name = st.selectbox("Start from…", list(STARTER_MOLECULES.keys()))
    smiles = st_ketcher(STARTER_MOLECULES[template_name], height=400)

    if not smiles or not smiles.strip():
        st.info("Draw a molecule above (or pick a template) and click **Apply** to see the prediction.")
        return

    st.divider()
    render_prediction_for(smiles, key_prefix="build")


# =====================================================================
st.title("Amine Capture Playground 🧪")

tab1, tab2, tab3 = st.tabs(["🔬 Test a molecule", "🧬 Build a molecule", "🏆 Screening leaderboard"])
with tab1:
    render_single_molecule()
with tab2:
    render_builder()
with tab3:
    render_leaderboard()
