#!/usr/bin/env python3
"""Export independent fixture for P119 calibrated CZ residual local Z phases."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_p118_flux_table_fixtures import base_calibration, coupled_circuit  # noqa: E402
from fixture_provenance import trusted_provenance  # noqa: E402

TOLERANCE = 1e-12
PROGRAM = "CZ G0102\nX2P Q01\nB Q01 Q02\nM Q01 Q02\n"


def calibration_with_phases(
    phases: list[float] | None,
    *,
    qubits: tuple[str, str] = ("Q01", "Q02"),
) -> dict[str, Any]:
    calibration = copy.deepcopy(base_calibration())
    coupler = calibration["couplers"]["G0102"]
    coupler["qubits"] = list(qubits)
    if phases is not None:
        coupler["qubit_phases_rad"] = phases
    return calibration


def residual_ops_for(
    phases: list[float], qubits: tuple[str, str]
) -> list[dict[str, Any]]:
    return [
        {
            "at_instruction_index": 1,
            "qubit": qubits[0],
            "radians": phases[0],
        },
        {
            "at_instruction_index": 1,
            "qubit": qubits[1],
            "radians": phases[1],
        },
    ]


def build_fixture() -> dict[str, Any]:
    phase_cases = [
        {
            "name": "default_zero",
            "qubit_phases_rad": None,
            "qubits": ["Q01", "Q02"],
            "expected_parsed_phases": [0.0, 0.0],
            "expected_residual_ops": [],
        },
        {
            "name": "explicit_zero",
            "qubit_phases_rad": [0.0, 0.0],
            "qubits": ["Q01", "Q02"],
            "expected_parsed_phases": [0.0, 0.0],
            "expected_residual_ops": [],
        },
        {
            "name": "phases_order_matches_qubits",
            "qubit_phases_rad": [0.4, -0.25],
            "qubits": ["Q01", "Q02"],
            "expected_parsed_phases": [0.4, -0.25],
            "expected_residual_ops": residual_ops_for(
                [0.4, -0.25], ("Q01", "Q02")
            ),
        },
        {
            "name": "swapped_qubit_order",
            "qubit_phases_rad": [0.4, -0.25],
            "qubits": ["Q02", "Q01"],
            "expected_parsed_phases": [0.4, -0.25],
            "expected_residual_ops": residual_ops_for(
                [0.4, -0.25], ("Q02", "Q01")
            ),
        },
    ]

    invalid_couplers: list[dict[str, Any]] = [
        {
            "name": "one_phase",
            "qubit_phases_rad": [0.4],
            "error_contains": "qubit_phases_rad",
        },
        {
            "name": "three_phases",
            "qubit_phases_rad": [0.1, 0.2, 0.3],
            "error_contains": "qubit_phases_rad",
        },
        {
            "name": "string_phase",
            "qubit_phases_rad": [0.1, "x"],
            "error_contains": "qubit_phases_rad",
        },
        {
            "name": "object_phases",
            "qubit_phases_rad": {"left": 0.1, "right": 0.2},
            "error_contains": "qubit_phases_rad",
        },
    ]

    return {
        "schema": "suqu.p119.cz_residual_z.v1",
        "provenance": trusted_provenance(
            "direct compiler semantics and independent NumPy schedule "
            "derivation; residual local Z phases are explicit virtual-Z "
            "rotations after each coupler CZ, not a hardware fidelity claim"
        ),
        "tolerance": {
            "absolute": TOLERANCE,
            "relative": TOLERANCE,
        },
        "program": PROGRAM,
        "coupled_circuit": coupled_circuit(),
        "base_calibration": base_calibration(),
        "phase_cases": phase_cases,
        "invalid_couplers": invalid_couplers,
        "merge_case": {
            "qubit_phases_rad": [0.4, -0.25],
            "synth_virtual_z_ops": [
                {"at_instruction_index": 1, "qubit": "Q01", "radians": 0.7},
                {
                    "at_instruction_index": 0,
                    "qubit": "Q02",
                    "radians": -0.1,
                },
            ],
            "expected_effective_ops": [
                {"at_instruction_index": 0, "qubit": "Q02", "radians": -0.1},
                {"at_instruction_index": 1, "qubit": "Q01", "radians": 0.7},
                {"at_instruction_index": 1, "qubit": "Q01", "radians": 0.4},
                {"at_instruction_index": 1, "qubit": "Q02", "radians": -0.25},
            ],
            "expected_x2p_gate_phase_rad": 1.1,
            "expected_measurement_basis_phases": {
                "Q01": 1.1,
                "Q02": -0.35,
            },
        },
    }


def main() -> None:
    output = (
        Path(__file__).resolve().parents[1]
        / "tests"
        / "fixtures"
        / "p119_cz_residual_z.json"
    )
    check = "--check" in sys.argv
    if "--output" in sys.argv:
        output = Path(sys.argv[sys.argv.index("--output") + 1])
    fixture = build_fixture()
    text = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    if check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit(f"p119 fixture drift: {output}")
        print(f"p119 CZ residual-Z fixture check OK: {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
