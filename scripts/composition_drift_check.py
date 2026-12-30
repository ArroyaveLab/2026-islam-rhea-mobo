# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "matplotlib>=3.8",
#     "numpy>=1.26",
#     "pandas>=2",
#     "scikit-learn>=1.4",
#     "scipy>=1.11",
# ]
# ///
"""Property rankings of alloys A1-A5 at the target and the measured (EDS) compositions (revision, Table 6 and Fig. 18).

The six properties are predicted with Gaussian-process emulators trained on data/predictions.csv
(the GP-inferred values for the 1,716 candidates). Because the candidates all have Co = Hf,
each measured composition is projected onto Co = Hf (Co and Hf replaced by their mean) before
prediction. Each property is the average of three emulators fitted to different random subsets
of 1,200 candidates.

Outputs (results/revision/):
- rank_comparison.csv: rankings at target and measured compositions and Spearman rho (Table 6)
- predicted_properties_new_EDS.csv: predicted values at both compositions
- composition_target_vs_measured.pdf/.png: target vs measured composition (Fig. 18)
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "revision"
ELEMENTS = ["Nb", "Mo", "Ta", "W", "Co", "Hf"]

# column in predictions.csv: (label, higher is better)
PROPERTIES = {
    "Yield Strength": ("Yield strength", True),
    "Young Modulus": ("Young's modulus", True),
    "Ductility": ("B/G (Pugh)", True),
    "Printability": ("Printability", True),
    "Lattice Misfit": ("Lattice misfit", False),
    "Crack Susceptibility": ("Crack susceptibility", False),
}
ELEMENT_COLORS = dict(zip(ELEMENTS, ["#1f4e9c", "#2a9d8f", "#e76f51", "#6d597a", "#d62828", "#f4a261"], strict=True))
ALLOY_MARKERS = {"A1": "o", "A2": "s", "A3": "^", "A4": "D", "A5": "v"}


def load_compositions() -> tuple[list[str], np.ndarray, np.ndarray, pd.DataFrame]:
    alloys = pd.read_csv(ROOT / "data" / "alloys_A1_A5.csv")
    target = alloys[[f"{e}_target" for e in ELEMENTS]].to_numpy() / 100
    measured = alloys[[f"{e}_measured" for e in ELEMENTS]].to_numpy()
    measured = measured / measured.sum(axis=1, keepdims=True)
    measured[:, 4] = measured[:, 5] = (measured[:, 4] + measured[:, 5]) / 2  # project onto Co = Hf
    return alloys["alloy"].tolist(), target, measured, alloys


def predict(
    data: pd.DataFrame, column: str, target: np.ndarray, measured: np.ndarray, n_fits: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Average of n_fits emulator GPs, each trained on a different random subset of 1,200 candidates."""
    nu, length_scale = (1.5, 0.05) if column == "Printability" else (2.5, 0.3)
    at_target, at_measured = [], []
    for seed in range(n_fits):
        idx = np.random.default_rng(seed).choice(len(data), 1200, replace=False)
        kernel = ConstantKernel() * Matern(np.ones(6) * length_scale, (1e-3, 1e2), nu=nu) + WhiteKernel(1e-4, (1e-8, 1))
        gp = GaussianProcessRegressor(kernel, normalize_y=True, random_state=seed)
        gp.fit(data[ELEMENTS].to_numpy()[idx], data[column].to_numpy()[idx])
        at_target.append(gp.predict(target))
        at_measured.append(gp.predict(measured))
    return np.mean(at_target, axis=0), np.mean(at_measured, axis=0)


def ranking(names: list[str], values: np.ndarray, higher_is_better: bool) -> str:
    order = np.argsort(-values if higher_is_better else values)
    return " > ".join(np.array(names)[order])


def plot_composition_parity(alloys: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(3.6, 3.4), dpi=200)
    ax.plot([0, 50], [0, 50], "--", color="k", lw=1, zorder=1)
    for _, row in alloys.iterrows():
        for element in ELEMENTS:
            ax.errorbar(
                row[f"{element}_target"],
                row[f"{element}_measured"],
                yerr=row[f"{element}_std"],
                fmt=ALLOY_MARKERS[row["alloy"]],
                ms=5,
                color=ELEMENT_COLORS[element],
                mec="k",
                mew=0.4,
                capsize=2,
                zorder=3,
            )
    element_handles = [
        plt.Line2D([], [], ls="", marker="o", color=ELEMENT_COLORS[e], mec="k", mew=0.4, label=e) for e in ELEMENTS
    ]
    alloy_handles = [
        plt.Line2D([], [], ls="", marker=m, color="#bbb", mec="k", mew=0.4, label=a) for a, m in ALLOY_MARKERS.items()
    ]
    ax.legend(handles=element_handles + alloy_handles, ncol=2, fontsize=6, frameon=False, loc="upper left")
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 50)
    ax.set_xlabel("Target composition (at.%)")
    ax.set_ylabel("Measured composition (at.%)")
    fig.tight_layout()
    fig.savefig(OUT / "composition_target_vs_measured.pdf")
    fig.savefig(OUT / "composition_target_vs_measured.png")


def main() -> None:
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ROOT / "data" / "predictions.csv")
    names, target, measured, alloys = load_compositions()

    rank_rows, value_rows = [], []
    for column, (label, higher) in PROPERTIES.items():
        y_target, y_measured = predict(data, column, target, measured)
        rank_rows.append(
            {
                "Property": label,
                "Ranking, target (best to worst)": ranking(names, y_target, higher),
                "Ranking, measured (best to worst)": ranking(names, y_measured, higher),
                "Spearman rho": round(spearmanr(y_target, y_measured).statistic, 2),
            }
        )
        value_rows += [
            {
                "Property": label,
                "Alloy": a,
                "Target": round(t, 3),
                "New EDS": round(m, 3),
                "Change (%)": round(100 * (m - t) / abs(t), 1),
            }
            for a, t, m in zip(names, y_target, y_measured, strict=True)
        ]

    ranks = pd.DataFrame(rank_rows)
    ranks.to_csv(OUT / "rank_comparison.csv", index=False)
    pd.DataFrame(value_rows).to_csv(OUT / "predicted_properties_new_EDS.csv", index=False)
    plot_composition_parity(alloys)
    print(ranks.to_string(index=False))


if __name__ == "__main__":
    main()
