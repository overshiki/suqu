#!/usr/bin/env python3
"""Export P134 single-qubit product-space LRU/RST lowering fixtures.

Calibration numbers are arbitrary user inputs (not Zuchongzhi chip data).
Expected sample grids/values and basis/collapse entries are computed
independently in Python from the pinned P133 effective-RWA product-space
model and the P132 schedule durations.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture_provenance import trusted_provenance  # noqa: E402


def sideband(duration, padding, shape, frequency, coupling, rise=None, points=None):
    value = {
        "frequency_ghz": frequency,
        "effective_coupling_ghz": coupling,
        "duration_ns": duration,
        "padding_ns": padding,
        "shape": shape,
    }
    if rise is not None:
        value["rise_ns"] = rise
    if points is not None:
        value["points"] = points
    return value


def calibration():
    lru = sideband(
        2.0,
        0.2,
        "erf_flat_top",
        1.82,
        0.0042,
        rise=0.2,
    )
    f_lru = sideband(
        2.0,
        0.2,
        "erf_flat_top",
        1.82,
        0.0042,
        rise=0.2,
    )
    e_rst = sideband(
        2.0,
        0.2,
        "table",
        1.57,
        0.0031,
        points=[
            [0.0, 0.0],
            [0.4, 0.35],
            [1.2, 1.0],
            [1.6, 0.0],
        ],
    )
    return {
        "frame": "rotating",
        "qubits": {
            "Q01": {
                "mode": 0,
                "f01_ghz": 4.93,
                "anharmonicity_ghz": -0.25,
                "pi": {
                    "shape": "cosine",
                    "duration_ns": 20.0,
                    "peak_amp": 0.06,
                },
                "pi_half": {
                    "shape": "cosine",
                    "duration_ns": 20.0,
                    "peak_amp": 0.03,
                },
                "resonator": {
                    "levels": 3,
                    "frequency_ghz": 6.5,
                    "kappa_per_ns": 0.01,
                    "coupling_ghz": 0.02,
                },
                "lru": lru,
                "rst": {"f_lru": f_lru, "e_rst": e_rst},
            }
        },
        "couplers": {},
    }


def envelope(sideband_value, active_time):
    padding = sideband_value["padding_ns"]
    duration = sideband_value["duration_ns"] - 2.0 * padding
    local = active_time - padding
    tolerance = 1e-9 * max(1.0, sideband_value["duration_ns"])
    if local < -tolerance or local > duration + tolerance:
        return 0.0
    local = max(0.0, min(duration, local))
    if sideband_value["shape"] == "erf_flat_top":
        rise = sideband_value["rise_ns"]
        width = 0.2123 * math.sqrt(2.0) * rise
        return 0.5 * (
            math.erf((local - rise / 2.0) / width)
            - math.erf((local - duration + rise / 2.0) / width)
        )
    points = sideband_value["points"]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= local <= x1:
            if x1 == x0:
                return y0
            fraction = (local - x0) / (x1 - x0)
            return y0 + fraction * (y1 - y0)
    return points[-1][1] if local >= points[-1][0] else points[0][1]


def pulse_grid(duration, sample_dt=None):
    target = sample_dt if sample_dt is not None else min(0.05, duration / 20.0)
    intervals = max(1, int(math.ceil(duration / target - 1e-12)))
    return [
        duration if index == intervals else index * duration / intervals
        for index in range(intervals + 1)
    ]


def sample_pulses(pulses, sample_dt=None):
    times = []
    for start, pulse in pulses:
        for local in pulse_grid(pulse["duration_ns"], sample_dt):
            time_value = start + local
            if not times or time_value > times[-1] + 1e-12 * max(1.0, time_value):
                times.append(time_value)
    samples = []
    for start, pulse in pulses:
        row = []
        for global_time in times:
            local = global_time - start
            tolerance = 1e-9 * max(1.0, pulse["duration_ns"])
            if local < -tolerance or local > pulse["duration_ns"] + tolerance:
                row.append(0.0)
            else:
                row.append(envelope(pulse, max(0.0, min(pulse["duration_ns"], local))))
        samples.append(row)
    return times, samples


def model_expected(qubit):
    levels = qubit["resonator"]["levels"]
    dim = 3 * levels
    kappa = qubit["resonator"]["kappa_per_ns"]
    collapse_nonzero = []
    for q in range(3):
        for r in range(1, levels):
            row = q * levels + r - 1
            col = q * levels + r
            collapse_nonzero.append(
                [row, col, math.sqrt(kappa) * math.sqrt(r), 0.0]
            )
    def coupling(sideband_value, kind):
        g = 2.0 * math.pi * sideband_value["effective_coupling_ghz"]
        if kind == "f_lru":
            a = 2 * levels + 0
            b = 1 * levels + 1
        else:
            a = 1 * levels + 0
            b = 0 * levels + 1
        return [[a, b, g, 0.0], [b, a, g, 0.0]]

    return {
        "basis_dim": dim,
        "levels": levels,
        "collapse_nonzero": collapse_nonzero,
        "f_lru_coupling_nonzero": coupling(qubit["lru"], "f_lru"),
        "e_rst_coupling_nonzero": coupling(qubit["rst"]["e_rst"], "e_rst"),
    }


def build_fixture():
    device = calibration()
    qubit = device["qubits"]["Q01"]
    lru_pulse = (0.0, qubit["lru"])
    f_rst = (0.0, qubit["rst"]["f_lru"])
    e_rst = (
        qubit["rst"]["f_lru"]["duration_ns"],
        qubit["rst"]["e_rst"],
    )
    lru_times, lru_samples = sample_pulses([lru_pulse])
    rst_times, rst_samples = sample_pulses([f_rst, e_rst])
    idle_start = qubit["rst"]["f_lru"]["duration_ns"] + qubit["rst"]["e_rst"]["duration_ns"]
    idle_times = [idle_start + index * 1.0 / 20.0 for index in range(21)]
    rst_idle_times = list(rst_times)
    for time_value in idle_times:
        if time_value > rst_idle_times[-1] + 1e-12:
            rst_idle_times.append(time_value)
    rst_idle_samples = []
    for start, pulse in (f_rst, e_rst):
        row = []
        for global_time in rst_idle_times:
            local = global_time - start
            tolerance = 1e-9 * max(1.0, pulse["duration_ns"])
            if local < -tolerance or local > pulse["duration_ns"] + tolerance:
                row.append(0.0)
            else:
                row.append(envelope(pulse, max(0.0, min(pulse["duration_ns"], local))))
        rst_idle_samples.append(row)

    programs = [
        {
            "name": "lru",
            "text": "LRU Q01\n",
            "expected": {
                "drive_kinds": ["f_lru"],
                "drive_matrices": [model_expected(qubit)["f_lru_coupling_nonzero"]],
                "time_points": lru_times,
                "drive_samples": lru_samples,
                "has_measurement": False,
            },
        },
        {
            "name": "rst",
            "text": "RST Q01\n",
            "expected": {
                "drive_kinds": ["f_lru", "e_rst"],
                "drive_matrices": [
                    model_expected(qubit)["f_lru_coupling_nonzero"],
                    model_expected(qubit)["e_rst_coupling_nonzero"],
                ],
                "time_points": rst_times,
                "drive_samples": rst_samples,
                "has_measurement": False,
            },
        },
        {
            "name": "rst_idle_measure",
            "text": "RST Q01\nB Q01\nI Q01 1.0\nB Q01\nM Q01\n",
            "expected": {
                "drive_kinds": ["f_lru", "e_rst"],
                "drive_matrices": [
                    model_expected(qubit)["f_lru_coupling_nonzero"],
                    model_expected(qubit)["e_rst_coupling_nonzero"],
                ],
                "time_points": rst_idle_times,
                "drive_samples": rst_idle_samples,
                "has_measurement": True,
            },
        },
    ]
    invalid_programs = [
        {
            "name": "ordinary_gate",
            "text": "LRU Q01\nB Q01\nX Q01\n",
            "error_contains": ["line 3", "ordinary gate", "effective sideband"],
        },
        {
            "name": "ordinary_rotation",
            "text": "LRU Q01\nB Q01\nH Q01\n",
            "error_contains": ["line 3", "ordinary rotation", "effective sideband"],
        },
        {
            "name": "multi_qubit_gate",
            "text": "LRU Q01\nB Q01\nX Q02\n",
            "error_contains": ["line 3", "ordinary gate", "effective sideband"],
        },
        {
            "name": "cnot",
            "text": "LRU Q01\nB Q01\nCNOT Q01 Q02\n",
            "error_contains": ["line 3", "CNOT", "does not support"],
        },
        {
            "name": "multi_qubit_measure",
            "text": "LRU Q01\nB Q01\nM Q01 Q02\n",
            "error_contains": ["line 3", "terminal measurement", "not one of the reset qubits"],
        },
        {
            "name": "reset_uncalibrated_qubit",
            "text": "LRU Q01\nB Q01\nRST Q02\n",
            "error_contains": ["line 3", "calibrated qubit", "Q02"],
        },
    ]
    return {
        "provenance": trusted_provenance(
            "independent Python math/numpy product-space LRU/RST lowering fixture"
        ),
        "schema": "suqu.p134.reset_lowering.v1",
        "tolerance": {"absolute": 1e-12, "relative": 1e-12},
        "calibration": device,
        "model": model_expected(qubit),
        "programs": programs,
        "invalid_programs": invalid_programs,
        "frame_validation": {
            "program": "LRU Q01\n",
            "error_contains": ["frame=lab", "interaction frame"],
        },
        "sample_dt_validation": {
            "program": "LRU Q01\n",
            "sample_dt": -0.05,
            "error_contains": ["sample_dt", "positive"],
        },
        "uncalibrated_qubit_error": {
            "program": "LRU Q02\n",
            "error_contains": ["line 1", "calibrated qubit", "Q02"],
        },
    }


def main() -> None:
    output = (
        Path(__file__).resolve().parents[1]
        / "tests"
        / "fixtures"
        / "p134_reset_lowering.json"
    )
    check = "--check" in sys.argv
    if "--output" in sys.argv:
        output = Path(sys.argv[sys.argv.index("--output") + 1])
    fixture = build_fixture()
    text = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    if check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit(f"p134 fixture drift: {output}")
        print(f"p134 reset lowering fixture check OK: {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
