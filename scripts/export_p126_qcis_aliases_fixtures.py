"""Export P126 MEASURE-alias and QCIS parity fixtures.

Expected error strings are written independently from the OCaml/Python
grammar rules; the coupled circuit and calibration templates come from the
existing P118 fixture exporter. No engine output is used as a reference.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_p118_flux_table_fixtures import base_calibration, coupled_circuit  # noqa: E402
from fixture_provenance import trusted_provenance  # noqa: E402

INVALID_PROGRAMS = [
    (
        "M\n",
        'QCIS line 1: measurement M requires at least one Q target',
    ),
    (
        "MEASURE\n",
        'QCIS line 1: measurement M requires at least one Q target',
    ),
    (
        "M Q01 Q01\n",
        'QCIS line 1: duplicate measurement target "Q01"',
    ),
    (
        "MEASURE Q01 Q01\n",
        'QCIS line 1: duplicate measurement target "Q01"',
    ),
    (
        "MEASURE X\n",
        'QCIS line 1: invalid qubit target "X" (expected a Q target followed by digits)',
    ),
    (
        "MEASURE Q01 G01\n",
        'QCIS line 1: invalid qubit target "G01" (expected a Q target followed by digits)',
    ),
    (
        "MEASURE Q01\nX Q01\n",
        "QCIS line 2: instruction after terminal measurement M",
    ),
    (
        "M Q01\nB Q01\nMEASURE Q01\n",
        "QCIS line 3: only one terminal measurement M is allowed",
    ),
    (
        "MEASURE Q01\nM Q01\n",
        "QCIS line 2: only one terminal measurement M is allowed",
    ),
    (
        "XY Q01\n",
        'QCIS line 1: instruction "XY" takes a Q target and an azimuth in radians',
    ),
    (
        "XY Q01 nan\n",
        'QCIS line 1: XY azimuth "nan" must be a finite number of radians',
    ),
    (
        "RZ Q01 inf\n",
        'QCIS line 1: RZ angle "inf" must be a finite number of radians',
    ),
    (
        "RXY Q01 0.1\n",
        'QCIS line 1: instruction "RXY" takes a Q target, an azimuth and an angle in radians',
    ),
    (
        "RX Q01 nan\n",
        'QCIS line 1: RX "nan" must be a finite number of radians',
    ),
    (
        "CNOT Q01 Q01\n",
        'QCIS line 1: CNOT control and target must be distinct qubits (got "Q01")',
    ),
    (
        "CNOT Q01\n",
        'QCIS line 1: instruction "CNOT" takes two Q targets (control and target)',
    ),
    (
        "B Q01 Q01\n",
        'QCIS line 1: duplicate barrier target "Q01"',
    ),
    (
        "I Q01 0\n",
        "QCIS line 1: idle duration 0 must be positive",
    ),
    (
        "I Q01 nan\n",
        'QCIS line 1: idle duration "nan" must be a positive finite number of nanoseconds',
    ),
    (
        "Z Q01 Q02\n",
        'QCIS line 1: instruction "Z" takes exactly one Q target',
    ),
    (
        "CZ G0102 G0102\n",
        'QCIS line 1: instruction "CZ" takes exactly one G coupler target',
    ),
    (
        "H X\n",
        'QCIS line 1: invalid qubit target "X" (expected a Q target followed by digits)',
    ),
]

DEFERRED_OPCODES = [
    ("SET", "SET Q01 0\n"),
    ("CMT", "CMT Q01 0\n"),
    ("SWP", "SWP Q01 Q02\n"),
    ("ISWP", "ISWP Q01 Q02\n"),
    ("SISWP", "SISWP Q01 Q02\n"),
    ("FSIM", "FSIM Q01 Q02 0.5\n"),
    ("CP", "CP Q01 Q02 0.5\n"),
    ("X12", "X12 Q01\n"),
    ("X23", "X23 Q01\n"),
    ("AXY", "AXY Q01 0 0 0\n"),
    ("DTN", "DTN Q01 0\n"),
    ("PLS", "PLS Q01 0\n"),
    ("PLSXY", "PLSXY Q01 0\n"),
    ("R", "R Q01\n"),
]


def fixture_float(value: float) -> str:
    return repr(float(value))


def build_fixture():
    valid_programs = [
        "X Q01\nY Q02\nX2P Q01\nX2M Q02\nY2P Q01\nY2M Q02\n",
        "XY Q01 0.35\nXY2P Q02 0.35\nXY2M Q01 0.35\n",
        "Z Q01\nS Q01\nSD Q01\nT Q01\nTD Q01\nRZ Q01 0.25\n",
        "H Q01\nRX Q01 0.5\nRY Q02 -0.5\nRXY Q01 0.3 0.5\n",
        "CNOT Q01 Q02\nB Q01 Q02\n",
        "B Q01 G0102 R0102\n",
        "I Q01 4.5\n",
        "M Q01 Q02\n",
        "MEASURE Q01 Q02\n",
        "X Q01\nB Q01\nMEASURE Q01\n",
    ]
    alias_pairs = [
        {
            "name": "single_measure",
            "program_m": "M Q01\n",
            "program_measure": "MEASURE Q01\n",
        },
        {
            "name": "multi_measure",
            "program_m": "M Q02 Q01\n",
            "program_measure": "MEASURE Q02 Q01\n",
        },
        {
            "name": "after_pi_half",
            "program_m": "X2P Q01\nB Q01\nM Q01\n",
            "program_measure": "X2P Q01\nB Q01\nMEASURE Q01\n",
        },
    ]
    builder_gate_cases = [
        {"opcode": "Z", "qubit": "Q01", "arguments": [], "text": "Z Q01"},
        {"opcode": "H", "qubit": "Q01", "arguments": [], "text": "H Q01"},
        {
            "opcode": "XY",
            "qubit": "Q01",
            "arguments": [0.35],
            "text": "XY Q01 " + fixture_float(0.35),
        },
        {
            "opcode": "RZ",
            "qubit": "Q01",
            "arguments": [0.25],
            "text": "RZ Q01 " + fixture_float(0.25),
        },
        {
            "opcode": "RXY",
            "qubit": "Q02",
            "arguments": [0.3, 0.5],
            "text": "RXY Q02 " + fixture_float(0.3) + " " + fixture_float(0.5),
        },
    ]
    return {
        "schema": "suqu.fixture.p126_qcis_aliases.v1",
        "provenance": trusted_provenance(
            "independent QCIS v1 grammar expectations for MEASURE as an exact "
            "alias of M, shared OCaml/Python validation wording, and deferred "
            "opcode rejection; P118 circuit/calibration templates; no engine "
            "output used as reference"
        ),
        "tolerance": 0.0,
        "coupled_circuit": coupled_circuit(),
        "calibration_template": base_calibration(),
        "valid_programs": valid_programs,
        "alias_pairs": alias_pairs,
        "builder_gate_cases": builder_gate_cases,
        "invalid_programs": [
            {"program": program, "error": error}
            for program, error in INVALID_PROGRAMS
        ],
        "deferred_opcodes": [
            {
                "opcode": opcode,
                "program": program,
                "error": (
                    f'QCIS line 1: unsupported QCIS instruction "{opcode}" '
                    "(not implemented in the QCIS v1 subset)"
                ),
            }
            for opcode, program in DEFERRED_OPCODES
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    fixture = build_fixture()
    output = args.output or (
        Path(__file__).resolve().parents[1]
        / "tests"
        / "fixtures"
        / "p126_qcis_aliases.json"
    )
    text = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    if args.check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit(f"P126 fixture mismatch: {output}")
        print(f"p126 QCIS alias fixture check OK: {output}")
        return
    output.write_text(text)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
