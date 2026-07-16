# 3D molecule viewer — turn a SMILES into an interactive 3D model.
#
# The 2D drawing shows connectivity; this shows the molecule's *shape in space*.
# RDKit computes a low-energy 3D conformer (a force-field best-guess geometry —
# not an experimental structure), then py3Dmol/3Dmol.js renders it as a ball-and-
# stick model you can rotate, spin, and zoom in the browser.

from rdkit import Chem
from rdkit.Chem import AllChem

import py3Dmol


def mol_to_3d_html(mol, width=420, height=360):
    """Embed a 3D conformer and return an interactive 3Dmol.js HTML viewer (or None)."""
    molH = Chem.AddHs(mol)

    # ETKDG is RDKit's good default 3D embedder; fall back to random coords if it fails.
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(molH, params) != 0:
        if AllChem.EmbedMolecule(molH, useRandomCoords=True, randomSeed=42) != 0:
            return None

    # Relax the geometry with a force field (MMFF, or UFF if MMFF has no params).
    try:
        if AllChem.MMFFHasAllMoleculeParams(molH):
            AllChem.MMFFOptimizeMolecule(molH)
        else:
            AllChem.UFFOptimizeMolecule(molH)
    except Exception:
        pass  # an un-optimized conformer is still fine to view

    molblock = Chem.MolToMolBlock(molH)

    view = py3Dmol.view(width=width, height=height)
    view.addModel(molblock, "mol")
    view.setStyle({"stick": {"radius": 0.12}, "sphere": {"scale": 0.28}})
    view.setBackgroundColor("0xffffff")
    view.zoomTo()
    view.spin(True)  # gentle auto-rotation so the 3D shape reads at a glance
    return view._make_html()
