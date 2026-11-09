# The sign convention of the target — the one place it is defined.
#
# READ THIS BEFORE RANKING ANYTHING.
#
# The dataset's targets are NOT raw rates. The source paper transforms them to a
# logarithmic scale with a *leading minus sign*:
#
#       CompRate_ylog = -log10( R_MD )          R_MD  = CO2 absorption rate
#       dG_MD_ylog    = -log10( -dG_MD )        dG_MD = free energy of absorption
#
# So **lower CompRate_ylog means FASTER CO2 capture.** Sorting descending — the
# intuitive "big number = good" reflex — ranks the *worst* molecules first.
#
# Evidence for the convention (checked, not assumed):
#   1. The paper's own screening notebook takes the antilog as `10**(-x)`:
#      CO2_chemical_solvents/src/Virtual_screening_Comprate.ipynb
#   2. Paper text (Commun. Chem. 2022, doi:10.1038/s42004-022-00654-y): "RMD and
#      dGMD values were transformed to a logarithmic scale" as -log10(RMD) and
#      -log10(-dGMD).
#   3. The data agrees with known amine kinetics. Ordering four tertiary amines
#      whose relative speeds are established in the literature:
#          TEA   pKa 8.09   ylog -0.169   (slowest classic tertiary alkanolamine)
#          MDEA  pKa 8.41   ylog -0.416   (industrial benchmark)
#          DMEA  pKa 9.46   ylog -0.530   (more basic, faster)
#          DEEA  pKa 9.74   ylog -0.684   (fastest of the four)
#      Monotonically decreasing ylog as the amines get faster.
#   4. It explains the r = -0.77 correlation between pKa and CompRate_ylog found
#      during EDA. For tertiary amines a higher pKa gives faster base-catalysed
#      CO2 hydration, which under a -log10 scale shows up as a *negative*
#      correlation. The chemistry was never backwards; the axis is inverted.


def rate_ratio(ylog, ref_ylog):
    """How many times faster a molecule is than a reference, from their ylog values.

    Both arguments are on the -log10 scale, so the subtraction runs
    reference-minus-molecule, not the other way round.

    >>> round(rate_ratio(-0.684, -0.416), 2)   # DEEA vs MDEA -> DEEA is faster
    1.85
    >>> round(rate_ratio(-0.169, -0.416), 2)   # TEA vs MDEA  -> TEA is slower
    0.57
    """
    return 10 ** (ref_ylog - ylog)


def sort_by_speed(df, column="pred_CompRate_ylog"):
    """Sort a candidate table fastest-first. Ascending, because lower ylog = faster."""
    return df.sort_values(column, ascending=True)


# Human-readable axis labels, so no caller has to re-derive the direction.
YLOG_LABEL = "CompRate_ylog (lower = faster capture)"
DG_YLOG_LABEL = "dG_MD_ylog (lower = more negative dG = stronger driving force)"
