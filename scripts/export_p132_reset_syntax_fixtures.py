#!/usr/bin/env python3
"""Export P132 reset syntax and scheduling fixtures.

The calibration numbers are arbitrary user calibration inputs (not Zuchongzhi
hardware constants).  The expected scheduling durations are computed by the
simple arithmetic documented in the fixture and are independent of the OCaml
implementation.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture_provenance import trusted_provenance  # noqa: E402


def sideband(duration, padding, shape, rise=None, points=None):
    value = {
        "frequency_ghz": 1.25,
        "effective_coupling_ghz": 0.004,
        "duration_ns": duration,
        "padding_ns": padding,
        "shape": shape,
    }
    if rise is not None:
        value["rise_ns"] = rise
    if points is not None:
        value["points"] = points
    return value


def erf_sideband(duration, padding, rise):
    return sideband(duration, padding, "erf_flat_top", rise=rise)


def table_sideband(duration, padding, active):
    points = [
        [0.0, 0.0],
        [active * 0.1, 1.0],
        [active * 0.9, 1.0],
        [active, 0.0],
    ]
    return sideband(duration, padding, "table", points=points)


def base_calibration():
    q01 = {
        "mode": 0,
        "f01_ghz": 4.9,
        "anharmonicity_ghz": -0.25,
        "pi": {
            "shape": "cosine",
            "duration_ns": 200.0,
            "peak_amp": 0.1,
            "drag_coeff": 0.0,
        },
        "pi_half": {
            "shape": "cosine",
            "duration_ns": 100.0,
            "peak_amp": 0.05,
            "drag_coeff": 0.0,
        },
        "resonator": {
            "levels": 3,
            "frequency_ghz": 6.9,
            "kappa_per_ns": 0.05,
            "coupling_ghz": 0.012,
        },
        "lru": erf_sideband(120.0, 10.0, 5.0),
        "rst": {
            "f_lru": erf_sideband(52.0, 4.0, 4.0),
            "e_rst": table_sideband(52.0, 4.0, 44.0),
        },
    }
    q02 = {
        "mode": 1,
        "f01_ghz": 5.1,
        "anharmonicity_ghz": -0.24,
        "pi": {
            "shape": "cosine",
            "duration_ns": 180.0,
            "peak_amp": 0.11,
            "drag_coeff": 0.0,
        },
        "pi_half": {
            "shape": "cosine",
            "duration_ns": 100.0,
            "peak_amp": 0.055,
            "drag_coeff": 0.0,
        },
        "resonator": {
            "levels": 2,
            "frequency_ghz": 7.1,
            "kappa_per_ns": 0.06,
            "coupling_ghz": 0.014,
        },
        "lru": erf_sideband(80.0, 8.0, 4.0),
        "rst": {
            "f_lru": erf_sideband(30.0, 2.0, 2.0),
            "e_rst": table_sideband(26.0, 2.0, 22.0),
        },
    }
    return {
        "frame": "rotating",
        "qubits": {"Q01": q01, "Q02": q02},
        "couplers": {},
        "readout": {},
    }


def calibration_without(qubit, field):
    calibration = base_calibration()
    del calibration["qubits"][qubit][field]
    return calibration


def valid_programs():
    return [
        {
            "name": "lru",
            "text": "LRU Q01\n",
            "instructions": [{"kind": "Lru", "line": 1, "qubit": "Q01"}],
            "physical": [{"name": "LRU", "targets": ["Q01"]}],
        },
        {
            "name": "rst",
            "text": "RST Q02\n",
            "instructions": [{"kind": "Rst", "line": 1, "qubit": "Q02"}],
            "physical": [{"name": "RST", "targets": ["Q02"]}],
        },
        {
            "name": "mixed_blocks",
            "text": "LRU Q01\nB Q01\nRST Q01\n",
            "instructions": [
                {"kind": "Lru", "line": 1, "qubit": "Q01"},
                {"kind": "Barrier", "line": 2},
                {"kind": "Rst", "line": 3, "qubit": "Q01"},
            ],
            "physical": [
                {"name": "LRU", "targets": ["Q01"]},
                {"name": "B", "targets": ["Q01"]},
                {"name": "RST", "targets": ["Q01"]},
            ],
        },
    ]


def schedule_case(name, text, total, block_durations, events):
    return {
        "name": name,
        "text": text,
        "total_duration_ns": total,
        "block_durations_ns": block_durations,
        "events": events,
    }


def event(kind, channel, line, start, end, pulse_duration, idle_after):
    return {
        "kind": kind,
        "channel": channel,
        "line": line,
        "start_ns": start,
        "end_ns": end,
        "pulse_duration_ns": pulse_duration,
        "idle_after_ns": idle_after,
    }


def schedule_cases():
    return [
        schedule_case(
            "lru_duration",
            "LRU Q01\n",
            120.0,
            [120.0],
            [event("Lru", "qubit Q01", 1, 0.0, 120.0, 120.0, 0.0)],
        ),
        schedule_case(
            "lru_table_or_other_qubit_same_block",
            "LRU Q01\nX2P Q02\nB Q02\nLRU Q02\n",
            200.0,
            [120.0, 80.0],
            [
                event("Lru", "qubit Q01", 1, 0.0, 120.0, 120.0, 0.0),
                event("Gate", "qubit Q02", 2, 0.0, 100.0, 100.0, 20.0),
                event("Lru", "qubit Q02", 4, 120.0, 200.0, 80.0, 0.0),
            ],
        ),
        schedule_case(
            "rst_duration_sum",
            "RST Q01\n",
            104.0,
            [104.0],
            [event("Rst", "qubit Q01", 1, 0.0, 104.0, 104.0, 0.0)],
        ),
        schedule_case(
            "rst_q02_duration",
            "RST Q02\n",
            56.0,
            [56.0],
            [event("Rst", "qubit Q02", 1, 0.0, 56.0, 56.0, 0.0)],
        ),
        schedule_case(
            "sequential_blocks",
            "LRU Q01\nB Q01\nRST Q01\n",
            224.0,
            [120.0, 104.0],
            [
                event("Lru", "qubit Q01", 1, 0.0, 120.0, 120.0, 0.0),
                event("Rst", "qubit Q01", 3, 120.0, 224.0, 104.0, 0.0),
            ],
        ),
    ]


def conflict_cases():
    return [
        {
            "name": "gate_before_lru_same_qubit",
            "text": "X Q01\nLRU Q01\n",
            "error_contains": [
                "line 2",
                "LRU/RST cannot overlap another instruction on qubit Q01",
            ],
        },
        {
            "name": "lru_before_gate_same_qubit",
            "text": "LRU Q01\nX Q01\n",
            "error_contains": [
                "line 2",
                "LRU/RST cannot overlap another instruction on qubit Q01",
            ],
        },
        {
            "name": "two_resets_same_qubit_same_block",
            "text": "LRU Q01\nRST Q01\n",
            "error_contains": [
                "line 2",
                "only one LRU/RST instruction is allowed in a block",
            ],
        },
        {
            "name": "two_resets_different_qubits_same_block",
            "text": "LRU Q01\nLRU Q02\n",
            "error_contains": [
                "line 2",
                "only one LRU/RST instruction is allowed in a block",
            ],
        },
        {
            "name": "reset_with_measurement_same_block",
            "text": "LRU Q01\nM Q01\n",
            "error_contains": [
                "line 2",
                "terminal measurement M must be the only instruction in its block",
            ],
        },
    ]


def missing_calibration_cases():
    return [
        {
            "name": "lru_missing_resonator",
            "text": "LRU Q01\n",
            "calibration": calibration_without("Q01", "resonator"),
            "error_contains": [
                "line 1",
                "missing calibration field \"resonator\" required by LRU",
            ],
        },
        {
            "name": "lru_missing_lru_descriptor",
            "text": "LRU Q01\n",
            "calibration": calibration_without("Q01", "lru"),
            "error_contains": [
                "line 1",
                "missing calibration field \"lru\" required by LRU",
            ],
        },
        {
            "name": "rst_missing_resonator",
            "text": "RST Q01\n",
            "calibration": calibration_without("Q01", "resonator"),
            "error_contains": [
                "line 1",
                "missing calibration field \"resonator\" required by RST",
            ],
        },
        {
            "name": "rst_missing_rst_descriptor",
            "text": "RST Q01\n",
            "calibration": calibration_without("Q01", "rst"),
            "error_contains": [
                "line 1",
                "missing calibration field \"rst\" required by RST",
            ],
        },
        {
            "name": "lru_unknown_qubit",
            "text": "LRU Q99\n",
            "calibration": base_calibration(),
            "error_contains": [
                "line 1",
                "qubit \"Q99\" is not in the calibration table",
            ],
        },
    ]


def invalid_syntax_cases():
    return [
        {
            "name": "lru_no_target",
            "text": "LRU\n",
            "error_contains": ["line 1", "instruction \"LRU\" takes exactly one Q target"],
        },
        {
            "name": "lru_two_targets",
            "text": "LRU Q01 Q02\n",
            "error_contains": ["line 1", "instruction \"LRU\" takes exactly one Q target"],
        },
        {
            "name": "rst_bad_target",
            "text": "RST G01\n",
            "error_contains": ["line 1", "invalid qubit target"],
        },
        {
            "name": "r_still_deferred",
            "text": "R Q01\n",
            "error_contains": [
                "line 1",
                "unsupported QCIS instruction \"R\" (not implemented in the QCIS v1 subset)",
            ],
        },
        {
            "name": "lru_after_measurement",
            "text": "M Q01\nLRU Q01\n",
            "error_contains": ["line 2", "instruction after terminal measurement M"],
        },
        {
            "name": "lowercase_opcode",
            "text": "lru Q01\n",
            "error_contains": ["line 1", "unsupported QCIS instruction"],
        },
    ]


def build_fixture():
    return {
        "schema": "suqu.p132.reset_syntax_schedule.v1",
        "provenance": trusted_provenance(
            "hand-authored QCIS LRU/RST grammar, calibrated-duration schedule "
            "arithmetic, and conflict/missing-calibration expectations for P132"
        ),
        "tolerance": {"absolute": 1e-12, "relative": 1e-12},
        "calibration": base_calibration(),
        "valid_programs": valid_programs(),
        "schedule_cases": schedule_cases(),
        "conflict_cases": conflict_cases(),
        "missing_calibration_cases": missing_calibration_cases(),
        "invalid_syntax_cases": invalid_syntax_cases(),
    }


def main() -> None:
    output = (
        Path(__file__).resolve().parents[1]
        / "tests"
        / "fixtures"
        / "p132_reset_syntax.json"
    )
    check = "--check" in sys.argv
    if "--output" in sys.argv:
        output = Path(sys.argv[sys.argv.index("--output") + 1])
    fixture = build_fixture()
    text = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    if check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit(f"p132 fixture drift: {output}")
        print(f"p132 reset syntax fixture check OK: {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
