#!/usr/bin/env python3
"""Export P133 effective-RWA single-qubit sideband model fixtures.

All calibration numbers are arbitrary user inputs (not Zuchongzhi chip data).
Expected matrices, erf/table samples and sequential pulse grids are computed
independently with Python math/numpy from the documented basis and formulas.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture_provenance import trusted_provenance  # noqa: E402

TWO_PI = 2.0 * math.pi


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
        44.0,
        4.0,
        "erf_flat_top",
        1.234,
        0.0042,
        rise=4.0,
    )
    rst = {
        "f_lru": sideband(
            28.0,
            3.0,
            "erf_flat_top",
            1.234,
            0.0042,
            rise=3.0,
        ),
        "e_rst": sideband(
            20.0,
            2.0,
            "table",
            2.345,
            0.0031,
            points=[
                [0.0, 0.0],
                [2.0, 0.4],
                [5.0, 1.0],
                [12.0, 1.0],
                [15.0, 0.6],
                [16.0, 0.0],
            ],
        ),
    }
    qubit = {
        "mode": 0,
        "f01_ghz": 4.2,
        "anharmonicity_ghz": -0.21,
        "pi": {
            "shape": "cosine",
            "duration_ns": 40.0,
            "peak_amp": 0.02,
        },
        "pi_half": {
            "shape": "cosine",
            "duration_ns": 40.0,
            "peak_amp": 0.01,
        },
        "resonator": {
            "levels": 3,
            "frequency_ghz": 6.1,
            "kappa_per_ns": 0.03,
            "coupling_ghz": 0.08,
        },
        "lru": lru,
        "rst": rst,
    }
    return {
        "frame": "rotating",
        "qubits": {"Q01": qubit},
    }


def real_matrix_rows(matrix):
    return [[float(value) for value in row] for row in matrix]


def model_expected(qubit):
    levels = qubit["resonator"]["levels"]
    dim = 3 * levels
    f01 = qubit["f01_ghz"]
    anh = qubit["anharmonicity_ghz"]
    fr = qubit["resonator"]["frequency_ghz"]
    kappa = qubit["resonator"]["kappa_per_ns"]
    qubit_energies = [0.0, TWO_PI * f01, TWO_PI * (2.0 * f01 + anh)]
    omega_r = TWO_PI * fr
    free = np.diag(
        [qubit_energies[q] + r * omega_r for q in range(3) for r in range(levels)]
    )
    exchange_f = np.zeros((dim, dim))
    i_f0 = 2 * levels + 0
    i_e1 = 1 * levels + 1
    exchange_f[i_f0, i_e1] = 1.0
    exchange_f[i_e1, i_f0] = 1.0
    exchange_e = np.zeros((dim, dim))
    i_e0 = 1 * levels + 0
    i_g1 = 0 * levels + 1
    exchange_e[i_e0, i_g1] = 1.0
    exchange_e[i_g1, i_e0] = 1.0
    collapse = np.zeros((dim, dim))
    for q in range(3):
        for r in range(1, levels):
            collapse[q * levels + (r - 1), q * levels + r] = (
                math.sqrt(kappa) * math.sqrt(r)
            )
    g_lru = TWO_PI * qubit["lru"]["effective_coupling_ghz"]
    g_e_rst = TWO_PI * qubit["rst"]["e_rst"]["effective_coupling_ghz"]
    coupling_lru = g_lru * exchange_f
    coupling_e_rst = g_e_rst * exchange_e
    return {
        "dim": dim,
        "levels": levels,
        "free_hamiltonian": real_matrix_rows(free),
        "static_hamiltonian": real_matrix_rows(np.zeros((dim, dim))),
        "exchange_f_lru": real_matrix_rows(exchange_f),
        "exchange_e_rst": real_matrix_rows(exchange_e),
        "collapse_operator": real_matrix_rows(collapse),
        "coupling_lru": real_matrix_rows(coupling_lru),
        "coupling_rst": real_matrix_rows(coupling_e_rst),
    }


def erf_normalized(active_time, active_duration, rise):
    width = 0.2123 * math.sqrt(2.0) * rise
    first = math.erf((active_time - rise / 2.0) / width)
    second = math.erf((active_time - active_duration + rise / 2.0) / width)
    return 0.5 * (first - second)


def sample_sideband(descriptor, local_time):
    duration = descriptor["duration_ns"]
    padding = descriptor["padding_ns"]
    active_duration = duration - 2.0 * padding
    active_time = local_time - padding
    if active_time < 0.0 or active_time > active_duration:
        return 0.0
    shape = descriptor["shape"]
    if shape == "erf_flat_top":
        return erf_normalized(active_time, active_duration, descriptor["rise_ns"])
    points = np.array(descriptor["points"], dtype=float)
    return float(np.interp(active_time, points[:, 0], points[:, 1]))


def sample_pulses_expected(pulses, sample_dt):
    grid = []
    for pulse in pulses:
        descriptor = pulse["sideband"]
        duration = descriptor["duration_ns"]
        intervals = max(1, math.ceil(duration / sample_dt - 1e-12))
        start = pulse["start_ns"]
        for index in range(intervals + 1):
            local = duration if index == intervals else duration * index / intervals
            time = start + local
            if not grid or time > grid[-1] + 1e-12 * max(1.0, time):
                grid.append(time)
    samples = []
    for pulse in pulses:
        descriptor = pulse["sideband"]
        start = pulse["start_ns"]
        end = start + descriptor["duration_ns"]
        tolerance = 1e-9 * max(1.0, descriptor["duration_ns"])
        row = []
        for time in grid:
            if time < start - tolerance or time > end + tolerance:
                row.append(0.0)
            else:
                row.append(sample_sideband(descriptor, time - start))
        samples.append(row)
    return {"time_points": grid, "samples": samples}


def build_fixture():
    device = calibration()
    qubit = device["qubits"]["Q01"]
    lru = qubit["lru"]
    rst = qubit["rst"]
    lru_pulse = {"kind": "F_lru", "start_ns": 0.0, "sideband": lru}
    rst_pulses = [
        {"kind": "F_lru", "start_ns": 0.0, "sideband": rst["f_lru"]},
        {
            "kind": "E_rst",
            "start_ns": rst["f_lru"]["duration_ns"],
            "sideband": rst["e_rst"],
        },
    ]
    lru_explicit_times = [0.0, 2.0, 4.0, 8.0, 20.0, 36.0, 40.0, 42.0, 44.0]
    table_explicit_times = [0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 16.0, 17.0, 18.0, 19.0, 20.0]
    invalid_cases = [
        ("resonator_none", "missing calibration field \"resonator\""),
        ("levels_1", "resonator levels must be at least 2"),
        ("f01_zero", "f01_ghz must be a positive finite"),
        ("f01_nan", "f01_ghz must be a positive finite"),
        ("anharmonicity_inf", "anharmonicity_ghz must be finite"),
        ("resonator_frequency_zero", "resonator frequency_ghz must be a positive finite"),
        ("kappa_zero", "resonator kappa_per_ns must be a positive finite"),
        ("kappa_negative", "resonator kappa_per_ns must be a positive finite"),
        ("kappa_nan", "resonator kappa_per_ns must be a positive finite"),
        ("coupling_zero", "resonator coupling_ghz must be a positive finite"),
        ("lru_none", "missing calibration field \"lru\" required by LRU"),
        ("rst_none", "missing calibration field \"rst\" required by RST"),
        ("lru_duration_nonpositive", "sideband duration_ns must be a positive finite"),
        ("lru_padding_negative", "sideband padding_ns must be a non-negative finite"),
        ("lru_padding_too_large", "active window duration_ns - 2*padding_ns must be positive"),
        ("lru_frequency_zero", "sideband frequency_ghz must be a positive finite"),
        ("lru_coupling_zero", "sideband effective_coupling_ghz must be a positive finite"),
        ("lru_erf_rise_zero", "erf_flat_top rise_ns must be a positive finite"),
        ("lru_erf_rise_too_large", "erf_flat_top requires 2*rise_ns < active_duration_ns"),
        ("lru_erf_rise_nan", "erf_flat_top rise_ns must be a positive finite"),
        ("lru_table_short", "sideband table shape must contain at least two"),
        ("lru_table_unsorted", "sideband table shape times must be strictly increasing"),
        ("lru_table_nonfinite", "sideband table shape must contain finite"),
        ("lru_table_start", "sideband table shape must start at 0 ns"),
        ("lru_table_end", "sideband table shape must end at active_duration_ns"),
        ("rst_f_lru_frequency_zero", "sideband frequency_ghz must be a positive finite"),
        ("rst_e_rst_padding_too_large", "active window duration_ns - 2*padding_ns must be positive"),
    ]
    return {
        "provenance": trusted_provenance(
            "independent Python math/numpy evaluation of the P133 effective-RWA "
            "qutrit x resonator sideband model, Eq. (5) erf/table envelopes and "
            "sequential pulse grid"
        ),
        "schema": "suqu.p133.sideband_model.v1",
        "tolerance": {"absolute": 1e-11, "relative": 1e-11},
        "calibration": device,
        "model": model_expected(qubit),
        "pulses": {
            "lru": lru_pulse,
            "rst": rst_pulses,
            "lru_active_duration_ns": lru["duration_ns"] - 2.0 * lru["padding_ns"],
            "e_rst_active_duration_ns": rst["e_rst"]["duration_ns"]
            - 2.0 * rst["e_rst"]["padding_ns"],
            "lru_frequency_rad_per_ns": TWO_PI * lru["frequency_ghz"],
            "lru_coupling_rad_per_ns": TWO_PI * lru["effective_coupling_ghz"],
            "rst_e_rst_frequency_rad_per_ns": TWO_PI * rst["e_rst"]["frequency_ghz"],
            "rst_e_rst_coupling_rad_per_ns": TWO_PI
            * rst["e_rst"]["effective_coupling_ghz"],
        },
        "lru_explicit_times": lru_explicit_times,
        "lru_explicit_samples": [
            sample_sideband(lru, time) for time in lru_explicit_times
        ],
        "table_explicit_times": table_explicit_times,
        "table_explicit_samples": [
            sample_sideband(rst["e_rst"], time) for time in table_explicit_times
        ],
        "lru_sequence_sample_dt": 4.0,
        "lru_sequence": sample_pulses_expected([lru_pulse], 4.0),
        "rst_sequence_sample_dt": 4.0,
        "rst_sequence": sample_pulses_expected(rst_pulses, 4.0),
        "invalid_cases": [
            {"name": name, "mutation": name, "error_contains": needle}
            for name, needle in invalid_cases
        ],
    }


def main() -> None:
    output = (
        Path(__file__).resolve().parents[1]
        / "tests"
        / "fixtures"
        / "p133_sideband_model.json"
    )
    check = "--check" in sys.argv
    if "--output" in sys.argv:
        output = Path(sys.argv[sys.argv.index("--output") + 1])
    fixture = build_fixture()
    text = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    if check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit(f"p133 fixture drift: {output}")
        print(f"p133 sideband model fixture check OK: {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
