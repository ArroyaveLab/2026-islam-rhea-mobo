# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "matplotlib>=3.8",
#     "numpy>=1.26",
#     "pandas>=2",
#     "scipy>=1.11",
# ]
# ///
"""Vegard's-law lattice parameters and BCC-B2 misfit at the measured compositions (revision, Fig. 21).

The BCC lattice parameter is the composition-weighted mean of the elemental BCC lattice
parameters of Nb, Mo, Ta and W (Co and Hf are assigned to the B2 phase). The B2 lattice
parameter is fixed at the CoHf value used in the manuscript. Misfit is (a_B2 - a_BCC) / a_BCC.

The script also repeats the sensitivity check of Section 3.6.1: the misfit column of
data/predictions.csv is replaced by the Vegard's-law estimate and the 17 selected alloys
(Table D.8) are tested for non-dominance among all feasible candidates (B/G > 2.5).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "revision"

A_BCC = {"Nb": 3.3004, "Mo": 3.147, "Ta": 3.3013, "W": 3.1652}  # Angstrom
A_B2 = 3.16  # Angstrom, reported for binary CoHf B2 (Panina et al., 2022)
REFRACTORY = list(A_BCC)

# Table D.8: the 17 non-dominated compositions (mole fractions Nb, Mo, Ta, W, Co, Hf)
SELECTED = np.array(
    [
        [0.20, 0.15, 0.30, 0.15, 0.10, 0.10],
        [0.20, 0.15, 0.35, 0.10, 0.10, 0.10],
        [0.15, 0.15, 0.30, 0.20, 0.10, 0.10],
        [0.25, 0.25, 0.25, 0.05, 0.10, 0.10],
        [0.25, 0.20, 0.30, 0.05, 0.10, 0.10],
        [0.30, 0.25, 0.20, 0.05, 0.10, 0.10],
        [0.20, 0.05, 0.25, 0.30, 0.10, 0.10],
        [0.20, 0.05, 0.20, 0.35, 0.10, 0.10],
        [0.25, 0.05, 0.25, 0.25, 0.10, 0.10],
        [0.15, 0.05, 0.30, 0.30, 0.10, 0.10],
        [0.45, 0.10, 0.10, 0.25, 0.05, 0.05],
        [0.50, 0.10, 0.10, 0.20, 0.05, 0.05],
        [0.45, 0.15, 0.10, 0.20, 0.05, 0.05],
        [0.45, 0.05, 0.15, 0.25, 0.05, 0.05],
        [0.25, 0.30, 0.10, 0.15, 0.10, 0.10],
        [0.25, 0.35, 0.10, 0.10, 0.10, 0.10],
        [0.30, 0.30, 0.10, 0.10, 0.10, 0.10],
    ]
)


def vegard_bcc(fractions: np.ndarray) -> np.ndarray:
    """BCC lattice parameter from Nb, Mo, Ta, W amounts (any units; renormalized)."""
    lattice = np.array([A_BCC[e] for e in REFRACTORY])
    return (fractions * lattice).sum(axis=1) / fractions.sum(axis=1)


def misfit_pct(a_bcc: np.ndarray, a_b2: float | np.ndarray = A_B2) -> np.ndarray:
    return 100 * (a_b2 - a_bcc) / a_bcc


def measured_alloys() -> pd.DataFrame:
    alloys = pd.read_csv(ROOT / "data" / "alloys_A1_A5.csv")
    measured = alloys[[f"{e}_measured" for e in REFRACTORY]].to_numpy()
    alloys["a_bcc_vegard"] = vegard_bcc(measured)
    alloys["a_b2_vegard"] = A_B2
    alloys["misfit_vegard_pct"] = misfit_pct(alloys["a_bcc_vegard"].to_numpy())
    return alloys


def plot_parity(alloys: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 4.0), dpi=200)
    lim = (3.14, 3.28)
    ax.plot(lim, lim, "--", color="k", lw=1)
    ax.scatter(alloys["a_bcc_vegard"], alloys["a_bcc_xrd"], color="#1f4e9c", label="BCC", zorder=3)
    ax.scatter(alloys["a_b2_vegard"], alloys["a_b2_xrd"], color="#b23a48", label="B2", zorder=3)
    for _, row in alloys.iterrows():
        ax.annotate(row["alloy"], (row["a_bcc_vegard"], row["a_bcc_xrd"]), xytext=(4, -3), textcoords="offset points", fontsize=7)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Vegard's-law lattice parameter (Å)")
    ax.set_ylabel("XRD lattice parameter (Å)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "lattice_parameter_parity.pdf")
    fig.savefig(OUT / "lattice_parameter_parity.png")


def vegard_sensitivity() -> tuple[int, list[int]]:
    """Return how many of the 17 selected alloys stay non-dominated with the Vegard misfit."""
    data = pd.read_csv(ROOT / "data" / "predictions.csv")
    composition = data[["Nb", "Mo", "Ta", "W", "Co", "Hf"]].to_numpy()
    misfit = misfit_pct(vegard_bcc(data[REFRACTORY].to_numpy()))
    objectives = np.c_[
        data["Printability"],
        data["Yield Strength"],
        -data["Crack Susceptibility"],
        -np.abs(misfit),
        data["Young Modulus"],
    ]
    feasible = objectives[data["Ductility"].to_numpy() > 2.5]
    selected = [int(np.argmin(np.abs(composition - s).sum(axis=1))) for s in SELECTED]
    dominated = [
        k + 1
        for k, i in enumerate(selected)
        if np.any(np.all(feasible >= objectives[i], axis=1) & np.any(feasible > objectives[i], axis=1))
    ]
    return len(SELECTED) - len(dominated), dominated


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    alloys = measured_alloys()
    columns = ["alloy", "a_bcc_xrd", "a_bcc_vegard", "a_b2_xrd", "a_b2_vegard", "misfit_xrd_pct", "misfit_vegard_pct"]
    alloys[columns].round(4).to_csv(OUT / "lattice_parameter_vegard.csv", index=False)
    print(alloys[columns].round(3).to_string(index=False))

    rho = spearmanr(alloys["misfit_vegard_pct"], alloys["misfit_xrd_pct"]).statistic
    print(
        f"\nVegard misfit {alloys['misfit_vegard_pct'].min():.2f}% to {alloys['misfit_vegard_pct'].max():.2f}%, "
        f"Spearman rho vs XRD = {rho:.2f}"
    )
    plot_parity(alloys)

    kept, dominated = vegard_sensitivity()
    print(f"Selected alloys non-dominated with the Vegard misfit: {kept} of {len(SELECTED)} (dominated: rows {dominated})")


if __name__ == "__main__":
    main()
