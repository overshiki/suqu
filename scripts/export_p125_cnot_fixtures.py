"""Export P125 textual CNOT fixtures.

The expected CNOT matrices are the exact computational-basis permutation
matrices built independently in Python. The coupled circuit, calibration
templates, and independent NumPy/SciPy provenance come from the existing
P119 fixture exporter. No engine output is used as a reference.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_p118_flux_table_fixtures import base_calibration, coupled_circuit  # noqa: E402
from fixture_provenance import trusted_provenance  # noqa: E402


def save_matrix(matrix):
    return [
        [{"re": float(value), "im": 0.0} for value in row]
        for row in matrix
    ]


def expected_cnot(control_first):
    if control_first:
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ]


def build_fixture():
    calibration_template = base_calibration()
    circuit = coupled_circuit()
    programs = {
        "control_first": "CNOT Q01 Q02\nB Q01 Q02\nM Q01 Q02\n",
        "swapped": "CNOT Q02 Q01\nB Q01 Q02\nM Q01 Q02\n",
    }
    cases = []
    for label, phases in [
        ("zero", [0.0, 0.0]),
        ("nonzero", [0.4, -0.25]),
        ("one_nonzero", [0.0, -0.375]),
    ]:
        calibration = copy.deepcopy(calibration_template)
        calibration["couplers"]["G0102"]["qubit_phases_rad"] = list(phases)
        for name, program in programs.items():
            cases.append(
                {
                    "name": f"{label}_{name}",
                    "phases": list(phases),
                    "program": program,
                    "control_first": name == "control_first",
                    "expected_matrix": save_matrix(
                        expected_cnot(name == "control_first")
                    ),
                }
            )
    ambiguous = copy.deepcopy(calibration_template)
    ambiguous["couplers"]["G0304"] = copy.deepcopy(
        ambiguous["couplers"]["G0102"]
    )
    missing = copy.deepcopy(calibration_template)
    missing["couplers"] = {}
    return {
        "schema": "suqu.fixture.p125_cnot.v1",
        "provenance": trusted_provenance(
            "independent exact computational-basis CNOT permutation matrices "
            "and P118 coupled circuit/calibration templates; no engine output "
            "used as reference and no hardware fidelity claim"
        ),
        "tolerance": 1e-12,
        "coupled_circuit": circuit,
        "calibration_template": calibration_template,
        "cases": cases,
        "invalid_programs": [
            "CNOT Q01\n",
            "CNOT Q01 Q01\n",
            "CNOT G0102 Q02\n",
            "CNOT Q01 G0102\n",
            "CNOT Q01 Q02 Q03\n",
        ],
        "ambiguous_calibration": ambiguous,
        "missing_calibration": missing,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    fixture = build_fixture()
    output = args.output or (
        Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "p125_cnot.json"
    )
    text = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    if args.check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit(f"P125 fixture mismatch: {output}")
        print(f"p125 CNOT fixture check OK: {output}")
        return
    output.write_text(text)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
