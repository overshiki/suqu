#!/usr/bin/env python3
"""Export independent P118 flux table/Slepian envelope fixtures.

The reference samples use only NumPy piecewise-linear interpolation and
SciPy's DPSS eigensolver; no OCaml compiler, engine output, pysuqu, or QuTiP
values are used.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.signal.windows import dpss

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture_provenance import trusted_provenance  # noqa: E402


TOLERANCE = 1e-12


def table_values(points: list[list[float]], times: list[float], peak: float):
    xs = np.asarray([p[0] for p in points], dtype=float)
    ys = np.asarray([p[1] for p in points], dtype=float)
    return (np.interp(times, xs, ys) * peak).tolist()


def slepian_point_table(terms: int, time_bandwidth: float, duration_ns: float):
    vector = dpss(terms, time_bandwidth, 1, sym=True)[0]
    peak_index = int(np.argmax(np.abs(vector)))
    vector = vector / abs(vector[peak_index])
    if vector[peak_index] < 0:
        vector = -vector
    times = np.linspace(0.0, duration_ns, terms)
    return [[float(t), float(v)] for t, v in zip(times, vector)]


def envelope_cases():
    table_points = [
        [0.0, 0.0],
        [2.0, 0.25],
        [6.0, 1.0],
        [10.0, 0.4],
        [12.0, 0.0],
    ]
    table_times = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 11.0, 12.0]
    table_peak = 0.4

    terms = 16
    time_bandwidth = 3.0
    duration = 15.0
    slepian_peak = 0.2
    slepian_points = slepian_point_table(terms, time_bandwidth, duration)
    slepian_times = [0.0, 0.5, 1.875, 4.0, 7.5, 11.0, 15.0]

    return [
        {
            "name": "table_piecewise",
            "envelope": {
                "shape": "table",
                "duration_ns": 12.0,
                "peak_amp": table_peak,
                "drag_coeff": 0.0,
                "points": table_points,
            },
            "sample_times_ns": table_times,
            "expected_values": table_values(
                table_points, table_times, table_peak
            ),
        },
        {
            "name": "slepian_dpss",
            "envelope": {
                "shape": "slepian",
                "duration_ns": duration,
                "peak_amp": slepian_peak,
                "drag_coeff": 0.0,
                "terms": terms,
                "time_bandwidth": time_bandwidth,
            },
            "points": slepian_points,
            "sample_times_ns": slepian_times,
            "expected_values": table_values(
                slepian_points, slepian_times, slepian_peak
            ),
        },
    ]


def coupled_circuit():
    return {
        "structure_index": [1, 1],
        "capacitance": [
            [8.5e-14, -2e-17],
            [-2e-17, 9.5e-14],
        ],
        "inductance": [
            [1e20, 1e20],
            [1e20, 1e20],
        ],
        "resistance": [
            [10000.0, 10500.0],
            [10500.0, 11000.0],
        ],
        "flux": [
            [0.125, 0.0],
            [0.0, -0.08],
        ],
        "trunc_ener_level": [3, 3],
        "junc_ratio": [
            [1.2, 1.0],
            [1.0, 1.1],
        ],
    }


def base_calibration():
    return {
        "frame": "rotating",
        "qubits": {
            "Q01": {
                "mode": 0,
                "f01_ghz": 4.627178457166741,
                "anharmonicity_ghz": -0.20748881623945667,
                "pi": {
                    "shape": "cosine",
                    "duration_ns": 20.0,
                    "peak_amp": 0.6438973531283141,
                    "sigma": 5.0,
                    "drag_coeff": 0.0,
                },
                "pi_half": {
                    "shape": "gaussian",
                    "duration_ns": 12.0,
                    "peak_amp": 0.4485384135185064,
                    "sigma": 3.0,
                    "drag_coeff": 0.0,
                },
            },
            "Q02": {
                "mode": 1,
                "f01_ghz": 4.277311156152743,
                "anharmonicity_ghz": -0.1861797696751113,
                "pi": {
                    "shape": "cosine",
                    "duration_ns": 20.0,
                    "peak_amp": 0.6438973531283141,
                    "sigma": 5.0,
                    "drag_coeff": 0.0,
                },
                "pi_half": {
                    "shape": "gaussian",
                    "duration_ns": 12.0,
                    "peak_amp": 0.44818766499541235,
                    "sigma": 3.0,
                    "drag_coeff": 0.0,
                },
            },
        },
        "couplers": {
            "G0102": {
                "qubits": ["Q01", "Q02"],
                "target_mode": 0,
                "flux": {
                    "shape": "cosine",
                    "duration_ns": 20.0,
                    "peak_amp": 0.05,
                    "sigma": 5.0,
                    "drag_coeff": 0.0,
                },
            }
        },
    }


def compiled_cases():
    cases = envelope_cases()
    table_flux = cases[0]["envelope"]
    slepian_flux = cases[1]["envelope"]
    return [
        {
            "name": "cz_table_flux",
            "program": "CZ G0102\n",
            "frame": "rotating",
            "flux": table_flux,
            "expected_total_duration_ns": 12.0,
        },
        {
            "name": "cz_slepian_flux",
            "program": "CZ G0102\n",
            "frame": "rotating",
            "flux": slepian_flux,
            "expected_total_duration_ns": 15.0,
        },
    ]


def invalid_envelopes():
    base_table = {
        "shape": "table",
        "duration_ns": 10.0,
        "peak_amp": 0.1,
        "drag_coeff": 0.0,
        "points": [[0.0, 0.0], [5.0, 1.0], [10.0, 0.0]],
    }

    def variant(**updates):
        value = json.loads(json.dumps(base_table))
        value.update(updates)
        return value

    base_slepian = {
        "shape": "slepian",
        "duration_ns": 10.0,
        "peak_amp": 0.1,
        "drag_coeff": 0.0,
        "terms": 8,
        "time_bandwidth": 2.0,
    }

    def slepian_variant(**updates):
        value = json.loads(json.dumps(base_slepian))
        value.update(updates)
        return value

    return [
        {
            "name": "table_not_strictly_increasing",
            "error_contains": "strictly increasing",
            "envelope": variant(points=[[0.0, 0.0], [5.0, 1.0], [4.0, 0.2], [10.0, 0.0]]),
        },
        {
            "name": "table_bad_start",
            "error_contains": "start at 0",
            "envelope": variant(points=[[0.5, 0.0], [5.0, 1.0], [10.0, 0.0]]),
        },
        {
            "name": "table_bad_end",
            "error_contains": "end at duration_ns",
            "envelope": variant(points=[[0.0, 0.0], [5.0, 1.0], [9.5, 0.0]]),
        },
        {
            "name": "table_too_short",
            "error_contains": "at least two",
            "envelope": variant(points=[[0.0, 0.0]]),
        },
        {
            "name": "table_nonzero_drag",
            "error_contains": "drag_coeff",
            "envelope": variant(drag_coeff=0.01),
        },
        {
            "name": "table_sigma",
            "error_contains": "sigma",
            "envelope": variant(sigma=1.0),
        },
        {
            "name": "table_wrong_shape_field",
            "error_contains": "only valid for shape",
            "envelope": {
                "shape": "cosine",
                "duration_ns": 10.0,
                "peak_amp": 0.1,
                "drag_coeff": 0.0,
                "points": [[0.0, 0.0], [10.0, 0.0]],
            },
        },
        {
            "name": "slepian_bad_bandwidth",
            "error_contains": "time_bandwidth",
            "envelope": slepian_variant(time_bandwidth=4.0),
        },
        {
            "name": "slepian_bad_terms",
            "error_contains": "terms",
            "envelope": slepian_variant(terms=1, time_bandwidth=0.25),
        },
        {
            "name": "slepian_wrong_shape_field",
            "error_contains": "only valid for shape",
            "envelope": {
                "shape": "table",
                "duration_ns": 10.0,
                "peak_amp": 0.1,
                "drag_coeff": 0.0,
                "points": [[0.0, 0.0], [10.0, 0.0]],
                "time_bandwidth": 2.0,
                "terms": 8,
            },
        },
        {
            "name": "table_qubit_only_flux",
            "target": "qubit",
            "error_contains": "only valid for a flux envelope",
            "envelope": base_table,
        },
        {
            "name": "slepian_qubit_only_flux",
            "target": "qubit",
            "error_contains": "only valid for a flux envelope",
            "envelope": base_slepian,
        },
    ]


def build_fixture():
    return {
        "schema": "suqu.p118.flux_table.v1",
        "provenance": trusted_provenance(
            "independent NumPy piecewise-linear interpolation and SciPy DPSS "
            "slepian sequence samples"
        ),
        "tolerance": {
            "absolute": TOLERANCE,
            "relative": TOLERANCE,
        },
        "envelope_cases": envelope_cases(),
        "coupled_circuit": coupled_circuit(),
        "base_calibration": base_calibration(),
        "compiled_cases": compiled_cases(),
        "invalid_envelopes": invalid_envelopes(),
    }


def main() -> None:
    output = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "p118_flux_table.json"
    check = "--check" in sys.argv
    if "--output" in sys.argv:
        output = Path(sys.argv[sys.argv.index("--output") + 1])
    fixture = build_fixture()
    text = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    if check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit(f"p118 fixture drift: {output}")
        print(f"p118 flux table fixture check OK: {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
