# Day 16 — Streamlit hello world
# Run me from the project root with:  streamlit run app/hello_streamlit.py
#
# The one mental model that explains ALL of Streamlit:
# every time the user touches a widget, this whole script re-runs top to bottom,
# and the page is redrawn from whatever the script outputs. No callbacks, no HTML.

import pandas as pd
import streamlit as st

st.title("Amine Capture Playground 🧪")
st.write("Hello, Streamlit! This is the seed of my Week 4 app.")

# Load the curated dataset (cached so it isn't re-read on every interaction)
@st.cache_data
def load_amines():
    return pd.read_csv("CO2_chemical_solvents/data/curated_amines.csv")

df = load_amines()

# A widget: its current value is just... a Python variable
min_pka = st.slider("Only show amines with pKa above:", 7.0, 10.0, 8.0, step=0.1)

filtered = df[df["pKa_b_25C"] >= min_pka]
st.write(f"**{len(filtered)} of {len(df)}** curated amines have pKa ≥ {min_pka}")

# An interactive table (sortable, scrollable) straight from a DataFrame
st.dataframe(filtered[["name", "amine_class", "pKa_b_25C", "k2_CO2_25C_L_mol_s"]])

# A chart in one line — how fast does each amine grab CO2?
st.subheader("CO2 reaction rate (k2, log scale would be fairer!)")
st.bar_chart(filtered.set_index("name")["k2_CO2_25C_L_mol_s"])

if st.button("Celebrate"):
    st.balloons()
