#!/usr/bin/env python3
"""Export independent sample fixtures for the P85 carrier/frame compiler.

The baseband envelope, its DRAG quadrature and the lab/rotating-frame sample
conventions are evaluated directly in NumPy from the documented formulas; no
Suqu engine or compiler output is used as a golden value.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ANHARMONICITY = -0.25


def waveform(peak, duration, shape, drag, dt, n):
    t = np.arange(n, dtype=float) * dt
    if shape == "cosine":
        s = 0.5 * (1.0 - np.cos(2.0 * np.pi * t / duration))
    elif shape == "square":
        s = np.ones(n)
    else:
        raise ValueError(shape)
    base = peak * s
    if drag != 0.0 and shape != "square":
        deriv = np.empty(n)
        deriv[0] = (base[1] - base[0]) / dt
        deriv[-1] = (base[-1] - base[-2]) / dt
        deriv[1:-1] = (base[2:] - base[:-2]) / (2.0 * dt)
        quad = drag * deriv / ANHARMONICITY
    else:
        quad = np.zeros(n)
    return t, base, quad


def sample_count(duration, dt):
    return int(np.floor(duration / dt + 0.5)) + 1


def as_pairs(values_re, values_im):
    return [[float(re), float(im)] for re, im in zip(values_re, values_im)]


def drive_case(fields, frame):
    duration = fields["duration"]
    dt = fields["sample_dt"]
    n = sample_count(duration, dt)
    t, i_values, q_values = waveform(
        fields["peak_amp"], duration, fields["shape"], fields.get("drag_coeff", 0.0), dt, n
    )
    carrier = fields.get("carrier_ghz", 0.0)
    phase = fields.get("phase", 0.0)
    frame = fields.get("frame", frame)
    if frame == "rotating" and carrier > 0.0:
        cos_p = np.cos(phase)
        sin_p = np.sin(phase)
        x = 0.5 * (i_values * cos_p - q_values * sin_p)
        y = -0.5 * (i_values * sin_p + q_values * cos_p)
        rows = [as_pairs(x, np.zeros(n)), as_pairs(y, np.zeros(n))]
    elif carrier > 0.0 or phase != 0.0:
        theta = 2.0 * np.pi * carrier * t + phase
        lab = i_values * np.cos(theta) - q_values * np.sin(theta)
        rows = [as_pairs(lab, np.zeros(n))]
    else:
        rows = [as_pairs(i_values, q_values)]
    return rows


def build_fixture():
    cases = []

    legacy = {
        "duration": 1.0,
        "sample_dt": 0.01,
        "shape": "cosine",
        "peak_amp": 0.5,
        "drag_coeff": 0.4,
    }
    cases.append(
        {
            "name": "legacy_baseband_cosine_drag",
            "kind": "drive",
            "drive": legacy,
            "expected_frame": "lab",
            "expected_drive_operands": 1,
            "expected_initial_state": None,
            "expected_samples": drive_case(legacy, "lab"),
        }
    )

    lab = {
        "duration": 1.0,
        "sample_dt": 0.01,
        "shape": "cosine",
        "peak_amp": 0.5,
        "drag_coeff": 0.4,
        "carrier_ghz": 1.2,
        "phase": -0.35,
        "frame": "lab",
    }
    cases.append(
        {
            "name": "lab_carrier_cosine_drag",
            "kind": "drive",
            "drive": lab,
            "expected_frame": "lab",
            "expected_drive_operands": 1,
            "expected_initial_state": None,
            "expected_samples": drive_case(lab, "lab"),
        }
    )

    rotating = {
        "duration": 1.0,
        "sample_dt": 0.02,
        "shape": "cosine",
        "peak_amp": 0.5,
        "drag_coeff": 0.4,
        "carrier_ghz": 1.2,
        "phase": 0.6,
        "frame": "rotating",
    }
    cases.append(
        {
            "name": "rotating_cosine_drag_phase",
            "kind": "drive",
            "drive": rotating,
            "expected_frame": "rotating",
            "expected_drive_operands": 2,
            "expected_initial_state": [1.0, 0.0, 0.0],
            "expected_samples": drive_case(rotating, "rotating"),
        }
    )

    gate_drive = {
        "duration": 1.0,
        "sample_dt": 0.01,
        "shape": "square",
        "peak_amp": 0.4,
        "drag_coeff": 0.0,
        "carrier_ghz": 1.2,
        "phase": 0.4,
        "frame": "rotating",
    }
    n = sample_count(1.0, 0.01)
    cases.append(
        {
            "name": "gate_rotating_square",
            "kind": "gate",
            "drive": gate_drive,
            "gate": {
                "f01_ghz": 4.7,
                "target_unitary": [[0.0, 1.0], [1.0, 0.0]],
                "basis": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            },
            "expected_phase_shift_rad": 0.0,
            "expected_drive_operands": 1,
            "expected_basis_operands": 2,
            "expected_samples": [as_pairs(np.full(n, 0.2), np.zeros(n))],
        }
    )

    legacy_gate = {
        "duration": 1.0,
        "sample_dt": 0.01,
        "shape": "square",
        "peak_amp": 0.4,
        "drag_coeff": 0.0,
        "frame": "rotating",
    }
    cases.append(
        {
            "name": "gate_legacy_rotating_baseband",
            "kind": "gate",
            "drive": legacy_gate,
            "gate": {
                "f01_ghz": 4.7,
                "target_unitary": [[0.0, 1.0], [1.0, 0.0]],
                "basis": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            },
            "expected_phase_shift_rad": 2.0 * np.pi * 4.7 * 1.0,
            "expected_drive_operands": 1,
            "expected_basis_operands": 0,
            "expected_samples": [as_pairs(np.full(n, 0.4), np.zeros(n))],
        }
    )

    return {
        "schema": "suqu.p85-carrier-fixtures.v1",
        "provenance": {
            "uses_engine_output_as_reference": False,
            "reference_class": "independent_numpy_scipy",
            "method": (
                "Direct NumPy evaluation of the documented envelope, DRAG and "
                "lab/rotating-frame sample formulas"
            ),
            "imports_pysuqu": False,
            "imports_qutip": False,
            "imports_qutip_test_stub": False,
            "numpy_version": np.__version__,
            "python_version": __import__("platform").python_version(),
        },
        "tolerance": {
            "relative": 1e-12,
            "absolute": 1e-12,
            "rationale": (
                "Closed-form trigonometric samples and central differences; "
                "only floating-point ordering differences are allowed."
            ),
        },
        "cases": cases,
    }


def normalized_json(fixture):
    return json.dumps(fixture, indent=2) + "\n"


def numerical_content(document):
    document = dict(document)
    provenance = dict(document["provenance"])
    for key in ("numpy_version", "python_version"):
        provenance.pop(key, None)
    document["provenance"] = provenance
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "tests/fixtures/p85_carrier.json",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        if numerical_content(checked_in) != numerical_content(json.loads(generated)):
            raise SystemExit(
                f"Fixture differs from generated numerical content: {args.output}"
            )
        print(f"P85 carrier fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent P85 carrier fixtures: {args.output}")


if __name__ == "__main__":
    main()
