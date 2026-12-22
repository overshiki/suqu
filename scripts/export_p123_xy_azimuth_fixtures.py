#!/usr/bin/env python3
"""Export independent fixture for P123 textual QCIS XY/XY2P/XY2M gates."""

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

TOLERANCE = 1e-12


def complex_json(value: complex) -> dict[str, float]:
    return {"re": float(value.real), "im": float(value.imag)}


def matrix_json(matrix: list[list[complex]]) -> list[list[dict[str, float]]]:
    return [[complex_json(value) for value in row] for row in matrix]


def logical_matrix(angle: float, azimuth: float) -> list[list[complex]]:
    """exp(-i angle/2 (cos(azimuth) X + sin(azimuth) Y))."""
    c = math.cos(angle / 2.0)
    s = math.sin(angle / 2.0)
    cos_az = math.cos(azimuth)
    sin_az = math.sin(azimuth)
    return [
        [complex(c, 0.0), complex(0.0, -s) * complex(cos_az, -sin_az)],
        [complex(0.0, -s) * complex(cos_az, sin_az), complex(c, 0.0)],
    ]


def physical_matrix(angle: float, phase: float) -> list[list[complex]]:
    """exp(+i angle/2 (sin(phase) X + cos(phase) Y)) from the lowerer."""
    c = math.cos(angle / 2.0)
    s = math.sin(angle / 2.0)
    sin_phase = math.sin(phase)
    cos_phase = math.cos(phase)
    # +i*s*(sin(p) X + cos(p) Y).
    return [
        [complex(c, 0.0), complex(s * cos_phase, s * sin_phase)],
        [complex(-s * cos_phase, s * sin_phase), complex(c, 0.0)],
    ]


def alias_cases() -> list[dict[str, Any]]:
    return [
        {
            "legacy": "X",
            "opcode": "XY",
            "azimuth": 0.0,
            "legacy_phase": 0.0,
            "xy_phase": 0.0,
            "angle": math.pi,
            "envelope": "pi",
        },
        {
            "legacy": "Y",
            "opcode": "XY",
            "azimuth": math.pi / 2.0,
            "legacy_phase": math.pi / 2.0,
            "xy_phase": math.pi / 2.0,
            "angle": math.pi,
            "envelope": "pi",
        },
        {
            "legacy": "X2P",
            "opcode": "XY2P",
            "azimuth": 0.0,
            "legacy_phase": 0.0,
            "xy_phase": 0.0,
            "angle": math.pi / 2.0,
            "envelope": "pi_half",
        },
        {
            "legacy": "Y2P",
            "opcode": "XY2P",
            "azimuth": math.pi / 2.0,
            "legacy_phase": math.pi / 2.0,
            "xy_phase": math.pi / 2.0,
            "angle": math.pi / 2.0,
            "envelope": "pi_half",
        },
        {
            "legacy": "X2M",
            "opcode": "XY2M",
            "azimuth": 0.0,
            "legacy_phase": math.pi,
            "xy_phase": -math.pi,
            "angle": math.pi / 2.0,
            "envelope": "pi_half",
        },
        {
            "legacy": "Y2M",
            "opcode": "XY2M",
            "azimuth": math.pi / 2.0,
            "legacy_phase": -math.pi / 2.0,
            "xy_phase": -math.pi / 2.0,
            "angle": math.pi / 2.0,
            "envelope": "pi_half",
        },
    ]


def gate_cases() -> list[dict[str, Any]]:
    gates = [
        ("XY", 0.37, math.pi, 0.37),
        ("XY", -2.1, math.pi, -2.1),
        ("XY2P", -1.2, math.pi / 2.0, -1.2),
        ("XY2P", 2.4, math.pi / 2.0, 2.4),
        ("XY2M", 0.8, math.pi / 2.0, 0.8 - math.pi),
        ("XY2M", -0.4, math.pi / 2.0, -0.4 - math.pi),
    ]
    result = []
    for opcode, azimuth, angle, phase in gates:
        result.append(
            {
                "opcode": opcode,
                "azimuth": azimuth,
                "angle": angle,
                "phase": phase,
                "logical_matrix": matrix_json(logical_matrix(angle, phase)),
                "physical_matrix": matrix_json(physical_matrix(angle, phase)),
            }
        )
    return result


def build_fixture() -> dict[str, Any]:
    program = (
        "XY Q01 0.37\n"
        "B Q01\n"
        "XY2P Q01 -1.2\n"
        "B Q01\n"
        "XY2M Q01 2.4\n"
        "B Q01\n"
        "M Q01\n"
    )
    virtual_z = [{"at_instruction_index": 1, "qubit": "Q01", "radians": 0.5}]
    phases = [0.37, -1.2, 2.4 - math.pi]
    return {
        "schema": "suqu.p123.xy_azimuth.v1",
        "provenance": trusted_provenance(
            "independent complex 2x2 matrix arithmetic for "
            "exp(-i alpha/2 (cos az X + sin az Y)) and "
            "exp(+i alpha/2 (sin phase X + cos phase Y)); "
            "the latter is the documented physical drive-phase lowerer convention"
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
        "aliases": alias_cases(),
        "gates": gate_cases(),
        "schedule_program": program,
        "schedule_virtual_z_ops": virtual_z,
        "schedule_expected_duration_ns": 44.0,
        "schedule_expected_phases": phases,
        "schedule_expected_virtual_phases": [phases[0], phases[1] + 0.5, phases[2] + 0.5],
        "schedule_expected_measurement_basis": 0.5,
        "invalid_target_program": "XY2M Q99 0.5\n",
        "invalid_programs": [
            "XY Q01\n",
            "XY Q01 0.5 0.2\n",
            "XY Q01 nan\n",
            "XY Q01 inf\n",
            "XY2P Q01 -inf\n",
            "XY2M Q01 abc\n",
            "XY Q01 0.5 extra\n",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = args.output or (
        Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "p123_xy_azimuth.json"
    )
    fixture = build_fixture()
    text = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    if args.check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit(f"P123 fixture mismatch: {output}")
        print(f"p123 XY azimuth fixture check OK: {output}")
        return
    output.write_text(text)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
