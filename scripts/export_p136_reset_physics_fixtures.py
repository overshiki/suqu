#!/usr/bin/env python3
"""Export P136 independent LRU/RST physical-model fixtures.

Expected density matrices and populations come from an independent NumPy/SciPy
Lindblad master-equation integration (solve_ivp DOP853) over the documented
qutrit x resonator product space, plus the supplementary Eq. (2) analytic
damped two-state curves for the underdamped and overdamped regimes.  No Suqu
compiler or engine output is used as a golden value.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture_provenance import trusted_provenance  # noqa: E402

TWO_PI = 2.0 * math.pi


def sideband(duration, padding, frequency, coupling, points, shape="table"):
    value = {
        "frequency_ghz": frequency,
        "effective_coupling_ghz": coupling,
        "duration_ns": duration,
        "padding_ns": padding,
        "shape": shape,
        "points": points,
    }
    return value


def calibration(levels=3, kappa=0.05):
    lru = sideband(
        10.0,
        1.0,
        1.82,
        0.03,
        [[0.0, 1.0], [8.0, 1.0]],
    )
    f_lru = sideband(
        10.0,
        1.0,
        1.82,
        0.03,
        [[0.0, 1.0], [8.0, 1.0]],
    )
    e_rst = sideband(
        10.0,
        1.0,
        1.57,
        0.03,
        [[0.0, 1.0], [8.0, 1.0]],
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
                    "levels": levels,
                    "frequency_ghz": 6.5,
                    "kappa_per_ns": kappa,
                    "coupling_ghz": 0.02,
                },
                "lru": lru,
                "rst": {"f_lru": f_lru, "e_rst": e_rst},
            }
        },
        "couplers": {},
    }


def product_index(levels, qubit_level, resonator_level):
    return qubit_level * levels + resonator_level


def exchange_matrix(levels, kind):
    matrix = np.zeros((3 * levels, 3 * levels), dtype=complex)
    if kind == "f_lru":
        first = product_index(levels, 2, 0)
        second = product_index(levels, 1, 1)
    elif kind == "e_rst":
        first = product_index(levels, 1, 0)
        second = product_index(levels, 0, 1)
    else:
        raise ValueError(kind)
    matrix[first, second] = 1.0
    matrix[second, first] = 1.0
    return matrix


def collapse_matrix(levels, kappa):
    matrix = np.zeros((3 * levels, 3 * levels), dtype=complex)
    scale = math.sqrt(kappa)
    for qubit_level in range(3):
        for resonator_level in range(1, levels):
            row = product_index(levels, qubit_level, resonator_level - 1)
            col = product_index(levels, qubit_level, resonator_level)
            matrix[row, col] = scale * math.sqrt(float(resonator_level))
    return matrix


def envelope(sideband_value, local_time_ns):
    duration_ns = sideband_value["duration_ns"]
    padding_ns = sideband_value["padding_ns"]
    active_ns = duration_ns - 2.0 * padding_ns
    active_time = local_time_ns - padding_ns
    tolerance = 1.0e-9 * max(1.0, duration_ns)
    if active_time < -tolerance or active_time > active_ns + tolerance:
        return 0.0
    active_time = max(0.0, min(active_ns, active_time))
    points = sideband_value["points"]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= active_time <= x1:
            if x1 == x0:
                return y0
            fraction = (active_time - x0) / (x1 - x0)
            return y0 + fraction * (y1 - y0)
    return points[-1][1] if active_time >= points[-1][0] else points[0][1]


def pulse_samples(pulses, time_points):
    rows = []
    for pulse in pulses:
        start = pulse["start_ns"]
        duration = pulse["descriptor"]["duration_ns"]
        tolerance = 1.0e-9 * max(1.0, duration)
        row = []
        for time_value in time_points:
            local = time_value - start
            if local < -tolerance or local > duration + tolerance:
                row.append(0.0)
            else:
                row.append(envelope(pulse["descriptor"], max(0.0, min(duration, local))))
        rows.append(row)
    return rows


def lindblad_rhs(hamiltonian, collapse_ops, rho):
    drho = -1j * (hamiltonian @ rho - rho @ hamiltonian)
    for operator in collapse_ops:
        dagger = operator.conj().T
        ldagl = dagger @ operator
        drho += operator @ rho @ dagger - 0.5 * (ldagl @ rho + rho @ ldagl)
    return drho


def integrate_case(case):
    levels = case["levels"]
    dim = 3 * levels
    times = np.asarray(case["time_points"], dtype=float)
    samples = np.asarray(case["drive_samples"], dtype=float)
    hamiltonians = []
    for entries in case["drive_operators"]:
        matrix = np.zeros((dim, dim), dtype=complex)
        for row, col, re, im in entries:
            matrix[row, col] = complex(re, im)
        hamiltonians.append(matrix)
    collapse = np.zeros((dim, dim), dtype=complex)
    for row, col, re, im in case["collapse_operator"]:
        collapse[row, col] = complex(re, im)
    initial = np.zeros(dim, dtype=complex)
    initial[case["initial_basis_index"]] = 1.0
    rho0 = np.outer(initial, initial.conj())

    def rhs(t, y):
        hamiltonian = np.zeros((dim, dim), dtype=complex)
        for index, matrix in enumerate(hamiltonians):
            hamiltonian += np.interp(t, times, samples[index]) * matrix
        return lindblad_rhs(hamiltonian, [collapse], y.reshape(dim, dim)).reshape(-1)

    solution = solve_ivp(
        rhs,
        (times[0], times[-1]),
        rho0.reshape(-1),
        t_eval=times,
        method="DOP853",
        rtol=1.0e-11,
        atol=1.0e-13,
    )
    assert solution.success, (case["name"], solution.message)
    return [solution.y[:, i].reshape(dim, dim) for i in range(len(times))]


def encode_matrix(matrix):
    return [
        [
            {"re": float(value.real), "im": float(value.imag)}
            for value in row
        ]
        for row in matrix
    ]


def sparse_entries(matrix):
    entries = []
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            if abs(value) > 0.0:
                entries.append([row, col, float(value.real), float(value.imag)])
    return entries


def drive_operator(levels, kind, coupling_ghz):
    g_rad = TWO_PI * coupling_ghz
    return g_rad * exchange_matrix(levels, kind)


def case_payload(name, levels, kappa, pulses, initial_index, time_points):
    collapse = collapse_matrix(levels, kappa)
    drive_operators = []
    for pulse in pulses:
        descriptor = pulse["descriptor"]
        drive_operators.append(
            sparse_entries(
                drive_operator(
                    levels,
                    pulse["kind"],
                    descriptor["effective_coupling_ghz"],
                )
            )
        )
    samples = pulse_samples(pulses, time_points)
    case = {
        "name": name,
        "levels": levels,
        "dim": 3 * levels,
        "kappa_per_ns": kappa,
        "pulses": pulses,
        "initial_basis_index": initial_index,
        "time_points": list(time_points),
        "drive_operators": drive_operators,
        "drive_samples": samples,
        "collapse_operator": sparse_entries(collapse),
    }
    densities = integrate_case(case)
    case["expected_final_density"] = encode_matrix(densities[-1])
    return case, densities


def analytic_population_curves(g_rad, kappa, times):
    """Supplementary Eq. (2) damped two-state exchange populations.

    The two-level exchange H = g*E couples |a,0> and |b,1>, and the resonator
    collapse removes |b,1> to |b,0> at rate kappa.  The no-jump amplitude in
    |a,0> obeys x'' + kappa x' + 4*g^2*x = 0 with x(0)=1, x'(0)=0.
    """
    times = np.asarray(times, dtype=float)
    gamma = 0.5 * kappa
    k = g_rad
    decay = np.exp(-0.5 * gamma * times)
    if k > 0.25 * kappa:
        omega = math.sqrt(k * k - 0.25 * gamma * gamma)
        amplitude_a = decay * (
            np.cos(omega * times) + (gamma / (2.0 * omega)) * np.sin(omega * times)
        )
        amplitude_b_sq = (k / omega) ** 2 * decay**2 * np.sin(omega * times) ** 2
    else:
        mu = math.sqrt(0.25 * gamma * gamma - k * k)
        amplitude_a = decay * (
            np.cosh(mu * times) + (gamma / (2.0 * mu)) * np.sinh(mu * times)
        )
        amplitude_b_sq = (k / mu) ** 2 * decay**2 * np.sinh(mu * times) ** 2
    population_a = amplitude_a**2
    population_b = amplitude_b_sq
    population_c = 1.0 - population_a - population_b
    return population_a, population_b, population_c


def analytic_case(name, kappa, levels=3):
    coupling_ghz = 0.03
    duration_ns = 8.0
    descriptor = {
        "frequency_ghz": 1.82,
        "effective_coupling_ghz": coupling_ghz,
        "duration_ns": duration_ns,
        "padding_ns": 0.0,
        "shape": "table",
        "points": [[0.0, 1.0], [duration_ns, 1.0]],
    }
    pulses = [
        {
            "kind": "f_lru",
            "start_ns": 0.0,
            "descriptor": descriptor,
        }
    ]
    time_points = [0.25 * index for index in range(33)]
    initial_index = product_index(levels, 2, 0)
    case, densities = case_payload(
        name, levels, kappa, pulses, initial_index, time_points
    )
    g_rad = TWO_PI * coupling_ghz
    pop_a, pop_b, pop_c = analytic_population_curves(g_rad, kappa, time_points)
    index_a = product_index(levels, 2, 0)
    index_b = product_index(levels, 1, 1)
    index_c = product_index(levels, 1, 0)
    for density, expected_a, expected_b, expected_c in zip(
        densities, pop_a, pop_b, pop_c
    ):
        assert abs(density[index_a, index_a].real - expected_a) < 1.0e-7
        assert abs(density[index_b, index_b].real - expected_b) < 1.0e-7
        assert abs(density[index_c, index_c].real - expected_c) < 1.0e-7
    case["regime"] = "underdamped" if g_rad > 0.25 * kappa else "overdamped"
    case["analytic_indices"] = [index_a, index_b, index_c]
    case["expected_analytic_populations"] = [
        [float(value) for value in pop_a],
        [float(value) for value in pop_b],
        [float(value) for value in pop_c],
    ]
    return case


def build_fixture():
    base_calibration = calibration()
    lru = base_calibration["qubits"]["Q01"]["lru"]
    rst = base_calibration["qubits"]["Q01"]["rst"]
    rst_mapping = {
        "f_lru": sideband(
            36.0,
            4.0,
            1.82,
            0.03,
            [[0.0, 1.0], [28.0, 1.0]],
        ),
        "e_rst": sideband(
            36.0,
            4.0,
            1.57,
            0.03,
            [[0.0, 1.0], [28.0, 1.0]],
        ),
    }
    f0 = product_index(3, 2, 0)
    e0 = product_index(3, 1, 0)
    g0 = product_index(3, 0, 0)

    direct_cases = []
    direct_specs = [
        (
            "f_lru_from_f0",
            3,
            0.05,
            [{"kind": "f_lru", "start_ns": 0.0, "descriptor": lru}],
            f0,
            [0.25 * index for index in range(41)],
        ),
        (
            "e_rst_from_e0",
            3,
            0.05,
            [{"kind": "e_rst", "start_ns": 0.0, "descriptor": rst["e_rst"]}],
            e0,
            [0.25 * index for index in range(41)],
        ),
        (
            "rst_sequential_from_g0",
            3,
            0.2,
            [
                {"kind": "f_lru", "start_ns": 0.0, "descriptor": rst_mapping["f_lru"]},
                {"kind": "e_rst", "start_ns": 36.0, "descriptor": rst_mapping["e_rst"]},
            ],
            g0,
            [0.5 * index for index in range(145)],
        ),
        (
            "rst_sequential_from_e0",
            3,
            0.2,
            [
                {"kind": "f_lru", "start_ns": 0.0, "descriptor": rst_mapping["f_lru"]},
                {"kind": "e_rst", "start_ns": 36.0, "descriptor": rst_mapping["e_rst"]},
            ],
            e0,
            [0.5 * index for index in range(145)],
        ),
        (
            "rst_sequential_from_f0",
            3,
            0.2,
            [
                {"kind": "f_lru", "start_ns": 0.0, "descriptor": rst_mapping["f_lru"]},
                {"kind": "e_rst", "start_ns": 36.0, "descriptor": rst_mapping["e_rst"]},
            ],
            f0,
            [0.5 * index for index in range(145)],
        ),
        (
            "lru_on_g0",
            3,
            0.05,
            [{"kind": "f_lru", "start_ns": 0.0, "descriptor": lru}],
            g0,
            [0.25 * index for index in range(41)],
        ),
        (
            "lru_on_e0",
            3,
            0.05,
            [{"kind": "f_lru", "start_ns": 0.0, "descriptor": lru}],
            e0,
            [0.25 * index for index in range(41)],
        ),
        (
            "lru_kappa_low",
            3,
            0.05,
            [{"kind": "f_lru", "start_ns": 0.0, "descriptor": lru}],
            f0,
            [0.25 * index for index in range(41)],
        ),
        (
            "lru_kappa_high",
            3,
            0.8,
            [{"kind": "f_lru", "start_ns": 0.0, "descriptor": lru}],
            f0,
            [0.25 * index for index in range(41)],
        ),
    ]
    for name, levels, kappa, pulses, initial_index, times in direct_specs:
        case, _ = case_payload(name, levels, kappa, pulses, initial_index, times)
        direct_cases.append(case)

    analytic_cases = [
        analytic_case("analytic_underdamped", 0.05),
        analytic_case("analytic_overdamped", 0.8),
    ]

    truncation_cases = []
    truncation_populations = {}
    for levels in (2, 3, 4):
        name = f"truncation_levels_{levels}"
        case, densities = case_payload(
            name,
            levels,
            0.05,
            [{"kind": "f_lru", "start_ns": 0.0, "descriptor": lru}],
            product_index(levels, 2, 0),
            [0.25 * index for index in range(41)],
        )
        final = densities[-1]
        indices = [
            product_index(levels, 2, 0),
            product_index(levels, 1, 1),
            product_index(levels, 1, 0),
        ]
        truncation_populations[levels] = np.array(
            [final[index, index].real for index in indices]
        )
        case["expected_selected_populations"] = {
            str(index): float(final[index, index].real) for index in indices
        }
        truncation_cases.append(case)
    convergence = float(
        np.max(np.abs(truncation_populations[3] - truncation_populations[4]))
    )

    invalid_cases = [
        {
            "name": "missing_resonator",
            "kind": "calibration_json",
            "mutation": "remove_resonator",
            "error_contains": 'missing calibration field "resonator"',
        },
        {
            "name": "invalid_kappa_zero",
            "kind": "calibration_json",
            "mutation": "kappa_zero",
            "error_contains": "must be positive",
        },
        {
            "name": "invalid_levels_one",
            "kind": "calibration_json",
            "mutation": "levels_one",
            "error_contains": "must be at least 2",
        },
        {
            "name": "overlapping_gate_with_lru",
            "kind": "qcis_compile",
            "program": "X Q01\nLRU Q01\n",
            "error_contains": ["line 1", "ordinary gate X is not modeled"],
        },
        {
            "name": "multiple_resets_same_block",
            "kind": "qcis_compile",
            "program": "LRU Q01\nRST Q01\n",
            "error_contains": ["line 2", "only one LRU/RST"],
        },
        {
            "name": "unsupported_cnot_with_rst",
            "kind": "qcis_compile",
            "program": "CNOT Q01 Q02\nRST Q01\n",
            "error_contains": ["line 1", "CNOT"],
        },
        {
            "name": "measurement_then_reset",
            "kind": "qcis_compile",
            "program": "M Q01\nLRU Q01\n",
            "error_contains": ["line 2", "terminal measurement"],
        },
        {
            "name": "reset_frame_lab",
            "kind": "qcis_compile",
            "program": "LRU Q01\n",
            "frame": "lab",
            "error_contains": ["frame=lab", "not supported"],
        },
    ]

    invalid_density_payloads = [
        {
            "name": "empty_densities",
            "payload": {"time_points": [], "densities": []},
            "error_contains": ["must contain densities"],
        },
        {
            "name": "ragged_density_matrix",
            "payload": {
                "time_points": [0.0],
                "densities": [[[1.0, 0.0], [0.0]]],
            },
            "error_contains": ["ragged"],
        },
        {
            "name": "non_square_density_matrix",
            "payload": {
                "time_points": [0.0],
                "densities": [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
            },
            "error_contains": ["square"],
        },
        {
            "name": "non_hermitian_density_matrix",
            "payload": {
                "time_points": [0.0],
                "densities": [[[0.5, 0.2], [0.1, 0.5]]],
            },
            "error_contains": ["Hermitian"],
        },
        {
            "name": "trace_two_density_matrix",
            "payload": {
                "time_points": [0.0],
                "densities": [[[1.0, 0.0], [0.0, 1.0]]],
            },
            "error_contains": ["trace one"],
        },
        {
            "name": "time_points_mismatch",
            "payload": {
                "time_points": [0.0, 1.0, 2.0],
                "densities": [[[1.0, 0.0], [0.0, 0.0]]],
            },
            "error_contains": ["same length"],
        },
    ]

    return {
        "provenance": trusted_provenance(
            "independent NumPy/SciPy solve_ivp DOP853 Lindblad integration of "
            "the P133 qutrit x resonator sideband model plus supplementary "
            "Eq. (2) analytic underdamped/overdamped population curves"
        ),
        "schema": "suqu.p136.reset_physics.v1",
        "tolerance": {"absolute": 1e-4, "relative": 1e-4},
        "calibration": base_calibration,
        "cases": direct_cases,
        "analytic_cases": analytic_cases,
        "truncation_cases": truncation_cases,
        "truncation_convergence_3_vs_4": convergence,
        "rst_mapping_min_ground_probability": 0.99,
        "invalid_cases": invalid_cases,
        "invalid_density_payloads": invalid_density_payloads,
    }


def main() -> None:
    output = (
        Path(__file__).resolve().parents[1]
        / "tests"
        / "fixtures"
        / "p136_reset_physics.json"
    )
    check = "--check" in sys.argv
    if "--output" in sys.argv:
        output = Path(sys.argv[sys.argv.index("--output") + 1])
    fixture = build_fixture()
    text = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    if check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit(f"p136 fixture drift: {output}")
        print(f"p136 reset physics fixture check OK: {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
