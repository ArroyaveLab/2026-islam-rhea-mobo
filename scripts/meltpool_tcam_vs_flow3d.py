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
TCAM and FLOW-3D width and depth in um). All points share one color; marker size
shows the LED. One figure is written for width (Fig. 16) and one for depth (Fig. 17).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "revision"

COLOR = "#1f4e9c"
LED_LEGEND = [0.05, 0.2, 0.8]
PANELS = [
    ("W", "width", 220, "fig_15_meltpool_width_parity_R2"),
    ("D", "depth", 550, "fig_16_meltpool_depth_parity_R2"),
]


def marker_size(led: np.ndarray | float) -> np.ndarray | float:
    return 8 + 90 * np.sqrt(led)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
        }
    )
    data = pd.read_csv(ROOT / "data" / "meltpool_tcam_vs_flow3d.csv")

    rows = []
    for key, name, limit, filename in PANELS:
        tcam, flow3d = data[f"{key}_TCAM"], data[f"{key}_F3D"]
        fig, ax = plt.subplots(figsize=(3.3, 3.3), dpi=300)
        ax.plot([0, limit], [0, limit], "k--", lw=0.9, zorder=1)
        ax.scatter(
            tcam,
            flow3d,
            s=marker_size(data["LED"]),
            color=COLOR,
            alpha=0.55,
            edgecolor="k",
            linewidth=0.4,
            zorder=3,
        )
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        ax.set_aspect("equal")
        ax.set_xlabel(f"TCAM melt-pool {name} (µm)")
        ax.set_ylabel(f"FLOW-3D AM melt-pool {name} (µm)")
        handles = [
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                mfc=COLOR,
                mec="k",
                mew=0.4,
                alpha=0.55,
                ms=np.sqrt(marker_size(v)),
                label=f"{v} J/mm",
            )
            for v in LED_LEGEND
        ]
        ax.legend(handles=handles, title="LED", loc="upper left", frameon=False, fontsize=7, title_fontsize=7, labelspacing=0.9)
        ax.tick_params(direction="in", top=True, right=True)
        fig.tight_layout()
        fig.savefig(OUT / f"{filename}.pdf")
        fig.savefig(OUT / f"{filename}.png")
        plt.close(fig)

        r, rho = pearsonr(tcam, flow3d).statistic, spearmanr(tcam, flow3d).statistic
        rows.append({"quantity": name, "pearson_r": round(r, 3), "spearman_rho": round(rho, 3), "n": len(data)})

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "meltpool_tcam_vs_flow3d_correlation.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
