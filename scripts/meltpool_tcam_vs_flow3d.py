# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "matplotlib>=3.8",
#     "numpy>=1.26",
#     "pandas>=2",
#     "scipy>=1.11",
# ]
# ///
"""Melt-pool width and depth: TCAM (Eagar-Tsai based) vs FLOW-3D AM single-track simulations (revision, Figs. 16-17).

Input: data/meltpool_tcam_vs_flow3d.csv, one row per alloy and laser condition
(power P in W, scan speed v in mm/s, linear energy density LED = P/v in J/mm,
TCAM and FLOW-3D width and depth in um). Points are colored by alloy and sized by LED.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "revision"

COLORS = {"A1": "#1f4e9c", "A2": "#2a9d8f", "A3": "#e76f51", "A4": "#6d597a", "A5": "#f4a261"}
LED_LEGEND = [0.05, 0.2, 0.4, 0.8]
PANELS = [("W", "width", 220), ("D", "depth", 550)]


def marker_size(led: np.ndarray | float) -> np.ndarray | float:
    return 20 + 180 * np.sqrt(led)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ROOT / "data" / "meltpool_tcam_vs_flow3d.csv")
    alloys = [a for a in COLORS if a in set(data["alloy"])]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=200)
    rows = []
    for ax, (key, name, limit) in zip(axes, PANELS, strict=True):
        tcam, flow3d = data[f"{key}_TCAM"], data[f"{key}_F3D"]
        ax.plot([0, limit], [0, limit], "--", color="#999", lw=1, zorder=1)
        for alloy in alloys:
            sub = data[data["alloy"] == alloy]
            ax.scatter(
                sub[f"{key}_TCAM"],
                sub[f"{key}_F3D"],
                s=marker_size(sub["LED"]),
                color=COLORS[alloy],
                alpha=0.8,
                edgecolor="white",
                linewidth=0.5,
                zorder=3,
            )
        r, rho = pearsonr(tcam, flow3d).statistic, spearmanr(tcam, flow3d).statistic
        rows.append({"quantity": name, "pearson_r": round(r, 3), "spearman_rho": round(rho, 3), "n": len(data)})
        ax.text(0.04, 0.96, f"Pearson r = {r:.2f}\nSpearman ρ = {rho:.2f}", transform=ax.transAxes, va="top", fontsize=9)
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        ax.set_xlabel(f"Melt-pool {name}, TCAM (µm)")
        ax.set_ylabel(f"Melt-pool {name}, FLOW-3D AM (µm)")
        ax.spines[["top", "right"]].set_visible(False)

    handles = [Line2D([], [], ls="", marker="o", ms=8, color=COLORS[a], label=a) for a in alloys]
    handles += [
        Line2D([], [], ls="", marker="o", color="#888", ms=np.sqrt(marker_size(v)), label=f"LED {v} J/mm" if i == 0 else f"{v}")
        for i, v in enumerate(LED_LEGEND)
    ]
    fig.legend(handles=handles, loc="center right", frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    fig.savefig(OUT / "meltpool_tcam_vs_flow3d.pdf")
    fig.savefig(OUT / "meltpool_tcam_vs_flow3d.png")

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "meltpool_tcam_vs_flow3d_correlation.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
