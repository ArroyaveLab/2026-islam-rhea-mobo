# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "pandas>=2",
# ]
# ///
"""Thermo-Calc yield strength at 1000 C for the literature comparison in the response to reviewers (Table RX1).

Requires a Thermo-Calc licence with TC-Python and the TCHEA7 database (tc_python is not on PyPI).
The setup matches the yield-strength objective in src/rhea_mobo/objective.py (TCHEA7,
BCC_B2#1 matrix, BCC_B2#2 precipitate, "Total yield strength"); only the temperature differs.

Alloys:
- four (HfCo)100-x(NbMo)x reference alloys (Panina et al., J. Alloys Compd. 927 (2022) 167013)
- A1-A5 at the target compositions
- A1-A5 at the measured (EDS) compositions, normalized to 100 at.%

Each alloy's system contains only the elements it holds (the reference alloys have no Ta or W).
"""

from pathlib import Path

import pandas as pd
from tc_python import CompositionUnit, TCPython

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "revision"
TEMPERATURE_C = 1000
ELEMENTS = ["Nb", "Mo", "Ta", "W", "Co", "Hf"]

REFERENCE_ALLOYS = [  # at.%, order Nb, Mo, Ta, W, Co, Hf
    ("(HfCo)90(NbMo)10", "reference", [5.0, 5.0, 0.0, 0.0, 45.0, 45.0]),
    ("(HfCo)75(NbMo)25", "reference", [12.5, 12.5, 0.0, 0.0, 37.5, 37.5]),
    ("(HfCo)40(NbMo)60", "reference", [30.0, 30.0, 0.0, 0.0, 20.0, 20.0]),
    ("(HfCo)25(NbMo)75", "reference", [37.5, 37.5, 0.0, 0.0, 12.5, 12.5]),
]


def alloy_list() -> list[tuple[str, str, list[float]]]:
    designed = pd.read_csv(ROOT / "data" / "alloys_A1_A5.csv")
    alloys = list(REFERENCE_ALLOYS)
    for kind in ("target", "measured"):
        alloys += [
            (f"{row['alloy']} {kind}", f"designed-{kind}", [row[f"{e}_{kind}"] for e in ELEMENTS])
            for _, row in designed.iterrows()
        ]
    return alloys


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with TCPython() as session:
        systems = {}
        for name, group, at_pct in alloy_list():
            fractions = [v / sum(at_pct) for v in at_pct]
            present = [(e, x) for e, x in zip(ELEMENTS, fractions, strict=True) if x > 0]
            elements = tuple(e for e, _ in present)
            if elements not in systems:
                systems[elements] = (
                    session.select_database_and_elements("TCHEA7", list(elements))
                    .without_default_phases()
                    .select_phase("BCC_B2#1")
                    .select_phase("BCC_B2#2")
                    .get_system()
                )
            calc = (
                systems[elements]
                .with_property_model_calculation("Yield Strength")
                .set_temperature(TEMPERATURE_C + 273)
                .set_composition_unit(CompositionUnit.MOLE_FRACTION)
            )
            for element, x in present[:-1]:  # the last element present (Hf) is dependent
                calc.set_composition(element, float(x))
            try:
                result = calc.set_argument("Matrix", "BCC_B2#1").set_argument("Precipitate-1", "BCC_B2#2").calculate()
                strength = result.get_value_of("Total yield strength")
            except Exception as error:  # noqa: BLE001 - keep going and record the failure
                print(f"{name}: calculation failed ({error})")
                strength = float("nan")
            print(f"{name}: {strength}")
            rows.append([name, group, *[round(100 * x, 2) for x in fractions], strength])

    columns = ["Alloy", "Group", *[f"{e} (at.%)" for e in ELEMENTS], f"Yield strength at {TEMPERATURE_C} C"]
    table = pd.DataFrame(rows, columns=columns)
    table.to_csv(OUT / f"yield_strength_{TEMPERATURE_C}C.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
