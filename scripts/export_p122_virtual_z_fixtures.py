#!/usr/bin/env python3
"""Export independent fixture for P122 textual QCIS virtual-Z gates."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_p118_flux_table_fixtures import base_calibration  # noqa: E402
from export_p119_cz_residual_z_fixtures import (  # noqa: E402
    calibration_with_phases,
)
from fixture_provenance import trusted_provenance  # noqa: E402

TOLERANCE = 1e-12


def phase_mappings() -> list[dict[str, Any]]:
    return [
        {"gate": "Z", "phase": "Z", "radians": math.pi},
        {"gate": "S", "phase": "S", "radians": math.pi / 2.0},
        {"gate": "SD", "phase": "SD", "radians": -math.pi / 2.0},
        {"gate": "T", "phase": "T", "radians": math.pi / 4.0},
        {"gate": "TD", "phase": "TD", "radians": -math.pi / 4.0},
        {"gate": "RZ", "phase": "RZ", "angle": 0.37, "radians": 0.37},
        {"gate": "RZ", "phase": "RZ", "angle": -1.25, "radians": -1.25},
    ]


def build_fixture() -> dict[str, Any]:
    parse_program = (
        "Z Q01\n"
        "S Q01\n"
        "SD Q01\n"
        "T Q01\n"
        "TD Q01\n"
        "RZ Q01 -1.25\n"
    )
    parse_expected = [
        {"line": 1, "gate": "Z", "phase": "Z", "qubit": "Q01", "radians": math.pi},
        {"line": 2, "gate": "S", "phase": "S", "qubit": "Q01", "radians": math.pi / 2.0},
        {"line": 3, "gate": "SD", "phase": "SD", "qubit": "Q01", "radians": -math.pi / 2.0},
        {"line": 4, "gate": "T", "phase": "T", "qubit": "Q01", "radians": math.pi / 4.0},
        {"line": 5, "gate": "TD", "phase": "TD", "qubit": "Q01", "radians": -math.pi / 4.0},
        {"line": 6, "gate": "RZ", "phase": "RZ", "qubit": "Q01", "radians": -1.25},
    ]

    all_phases = math.pi + math.pi / 2.0 - math.pi / 2.0 + math.pi / 4.0 - math.pi / 4.0 + 0.37
    chain_program = (
        "X Q01\n"
        "B Q01\n"
        "Z Q01\n"
        "B Q01\n"
        "S Q01\n"
        "B Q01\n"
        "SD Q01\n"
        "B Q01\n"
        "T Q01\n"
        "B Q01\n"
        "TD Q01\n"
        "B Q01\n"
        "RZ Q01 0.37\n"
        "B Q01\n"
        "X2P Q01\n"
        "B Q01\n"
        "M Q01\n"
    )
    simple_program = "X2P Q01\nB Q01\nZ Q01\nB Q01\nX2P Q01\nB Q01\nM Q01\n"
    baseline_program = "X2P Q01\nB Q01\nX2P Q01\nB Q01\nM Q01\n"

    merge_program = (
        "CZ G0102\n"
        "B G0102 Q01 Q02\n"
        "RZ Q01 0.25\n"
        "B Q01\n"
        "S Q01\n"
        "B Q01\n"
        "X2P Q01\n"
        "B Q01\n"
        "M Q01 Q02\n"
    )
    residual_phases = [0.11, -0.07]
    synth_op = {"at_instruction_index": 2, "qubit": "Q01", "radians": 0.3}
    q01_accumulated = residual_phases[0] + 0.25 + 0.3 + math.pi / 2.0

    return {
        "schema": "suqu.p122.virtual_z.v1",
        "provenance": trusted_provenance(
            "direct typed-instruction parser/validator semantics and independent "
            "NumPy-free phase arithmetic from the RZ(theta)=exp(-i theta Z/2) "
            "mapping and instruction-index merge rules"
        ),
        "tolerance": {"absolute": TOLERANCE, "relative": TOLERANCE},
        "calibration": base_calibration(),
        "calibration_residual": calibration_with_phases(residual_phases),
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
        "mappings": phase_mappings(),
        "parse_program": parse_program,
        "parse_expected": parse_expected,
        "schedule_cases": [
            {
                "name": "single_z",
                "program": simple_program,
                "expected_total_duration_ns": 24.0,
                "expected_gate_phases": [0.0, math.pi],
                "expected_measurement_basis": {"Q01": math.pi},
            },
            {
                "name": "all_fixed_and_rz",
                "program": chain_program,
                "expected_total_duration_ns": 32.0,
                "expected_gate_phases": [0.0, all_phases],
                "expected_measurement_basis": {"Q01": all_phases},
            },
        ],
        "baseline_program": baseline_program,
        "merge_case": {
            "name": "residual_textual_and_synth",
            "program": merge_program,
            "residual_qubit_phases_rad": residual_phases,
            "caller_virtual_z_ops": [synth_op],
            "expected_residual_ops": [
                {"at_instruction_index": 1, "qubit": "Q01", "radians": residual_phases[0]},
                {"at_instruction_index": 1, "qubit": "Q02", "radians": residual_phases[1]},
            ],
            "expected_total_duration_ns": 32.0,
            "expected_x2p_drive_phase_rad": q01_accumulated,
            "expected_measurement_basis": {
                "Q01": q01_accumulated,
                "Q02": residual_phases[1],
            },
        },
        "invalid_parse": [
            {"name": "z_no_qubit", "program": "Z\n", "error_contains": "one Q target"},
            {"name": "z_extra", "program": "Z Q01 extra\n", "error_contains": "one Q target"},
            {"name": "rz_no_angle", "program": "RZ Q01\n", "error_contains": "RZ"},
            {"name": "rz_nan", "program": "RZ Q01 nan\n", "error_contains": "finite"},
            {"name": "rz_inf", "program": "RZ Q01 inf\n", "error_contains": "finite"},
            {"name": "after_measure", "program": "M Q01\nZ Q01\n", "error_contains": "after"},
        ],
        "invalid_schedule": [
            {
                "name": "same_block_overlap",
                "program": "X2P Q01\nZ Q01\nB Q01\nM Q01\n",
                "error_contains": "overlaps",
            },
            {
                "name": "measure_not_only_instruction",
                "program": "Z Q01\nB Q01\nZ Q02\nM Q01\n",
                "error_contains": "measurement",
            },
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "p122_virtual_z.json"),
    )
    args = parser.parse_args()
    output = Path(args.output)
    document = build_fixture()
    text = json.dumps(document, indent=2, sort_keys=True) + "\n"
    if args.check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit(f"P122 fixture mismatch: {output}")
        print(f"p122 virtual-Z fixture check OK: {output}")
    else:
        output.write_text(text)
        print(f"wrote {output}")


if __name__ == "__main__":
    main()
