#!/usr/bin/env python3
"""Export independent fixture for P124 textual QCIS H/RX/RY/RXY gates."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_p118_flux_table_fixtures import base_calibration  # noqa: E402
from fixture_provenance import trusted_provenance  # noqa: E402

TOLERANCE = 1e-10


def complex_json(value: complex) -> dict[str, float]:
    return {"re": float(value.real), "im": float(value.imag)}


def matrix_json(matrix: list[list[complex]]) -> list[list[dict[str, float]]]:
    return [[complex_json(value) for value in row] for row in matrix]


def rotation_matrix(kind: str, azimuth: float | None, angle: float | None) -> list[list[complex]]:
    if kind == "H":
        h = 1.0 / math.sqrt(2.0)
        return [[complex(h, 0.0), complex(h, 0.0)], [complex(h, 0.0), complex(-h, 0.0)]]
    if kind == "RX":
        axis = (1.0, 0.0)
    elif kind == "RY":
        axis = (0.0, 1.0)
    else:
        assert azimuth is not None
        axis = (math.cos(azimuth), math.sin(azimuth))
    assert angle is not None
    c = math.cos(angle / 2.0)
    s = math.sin(angle / 2.0)
    ax, ay = axis
    # exp(-i angle/2 (ax X + ay Y)); X and Y are Pauli matrices.
    return [
        [complex(c, 0.0), complex(-s * ay, -s * ax)],
        [complex(s * ay, -s * ax), complex(c, 0.0)],
    ]


def case(name: str, program: str, kind: str, azimuth: float | None = None,
         angle: float | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "program": program,
        "kind": kind,
        "azimuth": azimuth,
        "angle": angle,
        "matrix": matrix_json(rotation_matrix(kind, azimuth, angle)),
    }


def cases() -> list[dict[str, Any]]:
    result = [
        case("H", "H Q01\n", "H"),
        case("RX_0", "RX Q01 0\n", "RX", angle=0.0),
        case("RX_pi2", "RX Q01 1.5707963267948966\n", "RX", angle=math.pi / 2.0),
        case("RX_pi", "RX Q01 3.141592653589793\n", "RX", angle=math.pi),
        case("RX_arb", "RX Q01 -2.3\n", "RX", angle=-2.3),
        case("RY_0", "RY Q01 0\n", "RY", angle=0.0),
        case("RY_pi2", "RY Q01 1.5707963267948966\n", "RY", angle=math.pi / 2.0),
        case("RY_pi", "RY Q01 3.141592653589793\n", "RY", angle=math.pi),
        case("RY_arb", "RY Q01 0.7\n", "RY", angle=0.7),
        case("RXY_X2P", "RXY Q01 0 1.5707963267948966\n", "RXY",
             azimuth=0.0, angle=math.pi / 2.0),
        case("RXY_Y", "RXY Q01 1.5707963267948966 3.141592653589793\n", "RXY",
             azimuth=math.pi / 2.0, angle=math.pi),
        case("RXY_arb", "RXY Q01 0.37 1.2\n", "RXY", azimuth=0.37, angle=1.2),
        case("RXY_neg", "RXY Q01 -1.1 -2.0\n", "RXY", azimuth=-1.1, angle=-2.0),
        case("RXY_pi", "RXY Q01 3.141592653589793 0.7853981633974483\n", "RXY",
             azimuth=math.pi, angle=math.pi / 4.0),
    ]
    return result


def build_fixture() -> dict[str, Any]:
    return {
        "schema": "suqu.p124.rotation_synthesis.v1",
        "provenance": trusted_provenance(
            "independent complex 2x2 Pauli-exponential closed forms for "
            "H, RX, RY, and RXY; the synthesis check reconstructs the "
            "physical rotating-frame pulse matrix from scheduled native "
            "XY/XY2P phases"
        ),
        "tolerance": {"absolute": TOLERANCE, "relative": TOLERANCE},
        "calibration": base_calibration(),
        "coupled_circuit": {
            "structure_index": [1, 1],
            "capacitance": [
                [8.5e-14, -2e-17],
                [-2e-17, 9.5e-14],
            ],
            "inductance": [[1e20, 1e20], [1e20, 1e20]],
            "resistance": [[10000.0, 10500.0], [10500.0, 11000.0]],
            "flux": [[0.125, 0.0], [0.0, -0.08]],
            "trunc_ener_level": [3, 3],
            "junc_ratio": [[1.2, 1.0], [1.0, 1.1]],
        },
        "cases": cases(),
        "invalid_target_program": "H Q99\n",
        "invalid_programs": [
            "H\n",
            "H Q01 Q02\n",
            "RX Q01\n",
            "RX Q01 0.5 0.2\n",
            "RX Q01 nan\n",
            "RX Q01 inf\n",
            "RY Q01 -inf\n",
            "RXY Q01 0.5\n",
            "RXY Q01 0.5 0.2 0.1\n",
            "RXY Q01 nan 0.5\n",
            "RXY Q01 0.5 inf\n",
            "RXY Q01 abc 0.5\n",
            "H Q01 extra\n",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = args.output or (
        Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "p124_rotation_synthesis.json"
    )
    fixture = build_fixture()
    text = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    if args.check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit(f"P124 fixture mismatch: {output}")
        print(f"p124 rotation synthesis fixture check OK: {output}")
        return
    output.write_text(text)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
