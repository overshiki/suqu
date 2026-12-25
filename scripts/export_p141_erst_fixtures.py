#!/usr/bin/env python3
"""Export independent P141 ERST fixtures.

The expected RWA drive operator, sampled pulse values, and final density
matrices are computed from first principles with NumPy/SciPy in the IR v1
tensor convention.  The fixture also includes the flux-modulated transmon
model (computed independently as in the P138 exporter), the scheduled ERST
window, and strict rejection cases.  No compiler or engine output is used as
a golden value.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fixture_provenance import trusted_provenance  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "p141_erst.json"
TWO_PI = 2.0 * np.pi
WORKSPACE = 11


def sparse_entries(matrix: np.ndarray, tol: float = 1.0e-14) -> list[list[float]]:
    entries: list[list[float]] = []
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = complex(matrix[row, col])
            if abs(value.real) <= tol and abs(value.imag) <= tol:
                continue
            entries.append([row, col, float(value.real), float(value.imag)])
    return entries


def encode_matrix(matrix: np.ndarray) -> list[list[dict[str, float]]]:
    return [
        [
            {"re": float(complex(value).real), "im": float(complex(value).imag)}
            for value in row
        ]
        for row in matrix
    ]


def sideband(duration: float, padding: float, frequency: float, coupling: float,
             points: list[list[float]]) -> dict:
    return {
        "frequency_ghz": frequency,
        "effective_coupling_ghz": coupling,
        "duration_ns": duration,
        "padding_ns": padding,
        "shape": "table",
        "points": points,
    }


def copied_qubit(include_flux: bool) -> dict:
    pulse = [[0.0, 1.0], [0.4, 1.0]]
    qubit = {
        "mode": 0,
        "f01_ghz": 4.2,
        "anharmonicity_ghz": -0.21,
        "pi": {
            "duration_ns": 20.0,
            "peak_amp": 0.06,
            "shape": "cosine",
        },
        "pi_half": {
            "duration_ns": 20.0,
            "peak_amp": 0.03,
            "shape": "cosine",
        },
        "resonator": {
            "frequency_ghz": 6.5,
            "kappa_per_ns": 0.05,
            "coupling_ghz": 0.02,
            "levels": 2,
        },
        "lru": sideband(0.5, 0.05, 1.82, 0.03, pulse),
        "rst": {
            "f_lru": sideband(0.5, 0.05, 1.82, 0.03, pulse),
            "e_rst": sideband(0.5, 0.05, 1.57, 0.03, pulse),
        },
    }
    if include_flux:
        qubit["flux_modulation"] = {
            "ec_ghz": 0.25,
            "ej0_ghz": 15.0,
            "flux_bias_phi0": 0.1,
            "modulation_amplitude_phi0": 0.1,
        }
    return qubit


def product_index(levels: int, qubit_level: int, resonator_level: int) -> int:
    return qubit_level * levels + resonator_level


def exchange_matrix(levels: int) -> np.ndarray:
    matrix = np.zeros((3 * levels, 3 * levels), dtype=complex)
    first = product_index(levels, 1, 0)
    second = product_index(levels, 0, 1)
    matrix[first, second] = 1.0
    matrix[second, first] = 1.0
    return matrix


def measurement_probabilities(rho: np.ndarray, levels: int) -> dict[str, float]:
    p0 = sum(
        complex(rho[product_index(levels, 0, resonator), product_index(levels, 0, resonator)]).real
        for resonator in range(levels)
    )
    p1 = sum(
        complex(rho[product_index(levels, 1, resonator), product_index(levels, 1, resonator)]).real
        for resonator in range(levels)
    )
    return {"measurement_Q01_0": float(p0), "measurement_Q01_1": float(p1)}


def collapse_matrix(levels: int, kappa: float) -> np.ndarray:
    matrix = np.zeros((3 * levels, 3 * levels), dtype=complex)
    scale = np.sqrt(kappa)
    for qubit_level in range(3):
        for resonator_level in range(1, levels):
            row = product_index(levels, qubit_level, resonator_level - 1)
            col = product_index(levels, qubit_level, resonator_level)
            matrix[row, col] = scale * np.sqrt(float(resonator_level))
    return matrix


def pulse_envelope(descriptor: dict, local_time: float) -> float:
    duration = float(descriptor["duration_ns"])
    padding = float(descriptor["padding_ns"])
    tolerance = 1.0e-9 * max(1.0, duration)
    if local_time < -tolerance or local_time > duration + tolerance:
        return 0.0
    active = duration - 2.0 * padding
    active_time = local_time - padding
    if active_time < 0.0 or active_time > active:
        return 0.0
    points = descriptor["points"]
    if active_time <= points[0][0]:
        return float(points[0][1])
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        if active_time <= t1:
            fraction = 0.0 if t1 == t0 else (active_time - t0) / (t1 - t0)
            return float(v0) + fraction * float(v1 - v0)
    return float(points[-1][1])


def sample_pulse(descriptor: dict, global_start: float,
                 time_points: np.ndarray) -> np.ndarray:
    duration = float(descriptor["duration_ns"])
    tolerance = 1.0e-9 * max(1.0, duration)
    values = np.zeros(len(time_points), dtype=float)
    for index, time_ns in enumerate(time_points):
        local = float(time_ns - global_start)
        if -tolerance <= local <= duration + tolerance:
            values[index] = pulse_envelope(
                descriptor, min(max(local, 0.0), duration)
            )
    return values


def time_points_for(descriptors: list[tuple[dict, float]],
                    sample_dt: float) -> np.ndarray:
    times: list[float] = []
    for descriptor, start in descriptors:
        duration = float(descriptor["duration_ns"])
        dt = min(sample_dt, duration / 20.0)
        count = int(round(duration / dt)) + 1
        for index in range(count):
            times.append(start + index * dt)
    return np.unique(np.round(np.array(times, dtype=float), 12))


def integrate_density(static_local: np.ndarray, flux_operators: list[np.ndarray],
                      collapse: np.ndarray, drive_samples: np.ndarray,
                      time_points: np.ndarray,
                      initial_index: int = 0) -> np.ndarray:
    dim = static_local.shape[0]
    if drive_samples.ndim == 1:
        drive_samples = drive_samples[None, :]
    initial = np.zeros(dim, dtype=complex)
    initial[initial_index] = 1.0
    rho0_vec = np.outer(initial, initial.conj()).reshape(-1)

    def hamiltonian_at(time: float) -> np.ndarray:
        h = static_local.astype(complex).copy()
        for k in range(drive_samples.shape[0]):
            coefficient = float(np.interp(time, time_points, drive_samples[k]))
            if coefficient != 0.0:
                h = h + coefficient * flux_operators[k]
        return h

    l_dag_l = collapse.conj().T @ collapse

    def rhs(time: float, y: np.ndarray) -> np.ndarray:
        rho = y.reshape(dim, dim)
        h = hamiltonian_at(time)
        drho = -1j * (h @ rho - rho @ h)
        drho += collapse @ rho @ collapse.conj().T - 0.5 * (
            l_dag_l @ rho + rho @ l_dag_l
        )
        return drho.reshape(-1)

    solution = solve_ivp(
        rhs,
        (float(time_points[0]), float(time_points[-1])),
        rho0_vec,
        method="DOP853",
        t_eval=time_points,
        rtol=1.0e-10,
        atol=1.0e-12,
        max_step=0.0025,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    final = solution.y[:, -1].reshape(dim, dim)
    return 0.5 * (final + final.conj().T)


def fock_annihilation(levels: int) -> np.ndarray:
    a = np.zeros((levels, levels), dtype=float)
    for n in range(1, levels):
        a[n - 1, n] = np.sqrt(float(n))
    return a


def real_power(matrix: np.ndarray, exponent: int) -> np.ndarray:
    result = np.eye(matrix.shape[0], dtype=float)
    for _ in range(exponent):
        result = result @ matrix
    return result


def coefficient_values(ec_ghz: float, ej_ghz: float) -> np.ndarray:
    ec_rad = TWO_PI * ec_ghz
    ej_rad = TWO_PI * ej_ghz
    harmonic = np.sqrt(8.0 * ec_rad * ej_rad)
    phi_scale = np.sqrt(4.0 * ec_rad / harmonic)
    phi2 = phi_scale * phi_scale
    phi4 = phi2 * phi2
    phi6 = phi4 * phi2
    phi8 = phi4 * phi4
    return np.array(
        [
            harmonic,
            -ej_rad * phi4 / 24.0,
            ej_rad * phi6 / 720.0,
            -ej_rad * phi8 / 40320.0,
        ],
        dtype=float,
    )


def ej_from_phi(ej0_ghz: float, phi_phi0: float) -> float:
    return ej0_ghz * abs(float(np.cos(np.pi * phi_phi0)))


def sorted_symmetric_eigenvectors(matrix: np.ndarray):
    values, vectors = np.linalg.eigh(matrix)
    order = np.argsort(values)
    values = values[order]
    vectors = vectors[:, order]
    for col in range(vectors.shape[1]):
        pivot = int(np.argmax(np.abs(vectors[:, col])))
        if vectors[pivot, col] < 0.0:
            vectors[:, col] = -vectors[:, col]
    return values, vectors


def transmon_model(qubit: dict) -> dict:
    flux = qubit["flux_modulation"]
    resonator = qubit["resonator"]
    ec_ghz = float(flux["ec_ghz"])
    ej0_ghz = float(flux["ej0_ghz"])
    bias = float(flux["flux_bias_phi0"])
    amplitude = float(flux["modulation_amplitude_phi0"])
    ej_bias = ej_from_phi(ej0_ghz, bias)
    annihilation = fock_annihilation(WORKSPACE)
    creation = annihilation.T
    phase = annihilation + creation
    number = np.diag(np.arange(WORKSPACE, dtype=float))
    raw_operators = [
        number,
        real_power(phase, 4),
        real_power(phase, 6),
        real_power(phase, 8),
    ]
    base_coefficients = coefficient_values(ec_ghz, ej_bias)
    static_workspace = np.zeros((WORKSPACE, WORKSPACE), dtype=float)
    for coefficient, operator in zip(base_coefficients, raw_operators):
        static_workspace += coefficient * operator
    _, vectors = sorted_symmetric_eigenvectors(static_workspace)
    projected = [
        np.array(
            [
                [
                    sum(
                        vectors[p, i] * op[p, q] * vectors[q, j]
                        for p in range(WORKSPACE)
                        for q in range(WORKSPACE)
                    )
                    for j in range(3)
                ]
                for i in range(3)
            ],
            dtype=float,
        )
        for op in raw_operators
    ]
    charge_workspace = 0.5 * (annihilation - creation)
    charge_real = np.array(
        [
            [
                sum(
                    vectors[p, i] * charge_workspace[p, q] * vectors[q, j]
                    for p in range(WORKSPACE)
                    for q in range(WORKSPACE)
                )
                for j in range(3)
            ]
            for i in range(3)
        ],
        dtype=float,
    )
    charge = -1j * charge_real
    levels = int(resonator["levels"])
    identity_q = np.eye(3, dtype=complex)
    identity_r = np.eye(levels, dtype=complex)
    a_r = np.zeros((levels, levels), dtype=complex)
    for n in range(1, levels):
        a_r[n - 1, n] = np.sqrt(float(n))
    phase_r = a_r + a_r.T
    resonator_diag = np.diag([float(n) for n in range(levels)]).astype(complex)
    lift_q = lambda op: np.kron(op, identity_r)
    lift_r = lambda op: np.kron(identity_q, op)
    transmon_static = sum(base_coefficients[k] * projected[k] for k in range(4))
    transmon_local = lift_q(transmon_static.astype(complex))
    resonator_h = TWO_PI * resonator["frequency_ghz"] * lift_r(resonator_diag)
    free_local = transmon_local + resonator_h
    coupling = TWO_PI * resonator["coupling_ghz"] * np.kron(2.0 * charge, phase_r)
    static_local = free_local + coupling
    flux_operators = [lift_q(op.astype(complex)) for op in projected]
    return {
        "levels": levels,
        "dim": 3 * levels,
        "bias": bias,
        "amplitude": amplitude,
        "ej0_ghz": ej0_ghz,
        "ec_ghz": ec_ghz,
        "base_coefficients": base_coefficients,
        "flux_operators": flux_operators,
        "static_local": static_local,
        "free_local": free_local,
        "collapse": np.sqrt(float(resonator["kappa_per_ns"])) * lift_r(a_r),
    }


def flux_samples(model: dict, qubit: dict, descriptor: dict,
                 time_points: np.ndarray) -> tuple[np.ndarray, list[float]]:
    samples = np.zeros((4, len(time_points)), dtype=float)
    phi_values = np.full(len(time_points), model["bias"], dtype=float)
    duration = float(descriptor["duration_ns"])
    tolerance = 1.0e-9 * max(1.0, duration)
    frequency = float(descriptor["frequency_ghz"])
    for index, time_ns in enumerate(time_points):
        local = float(time_ns)
        if -tolerance <= local <= duration + tolerance:
            clamped = min(max(local, 0.0), duration)
            envelope = pulse_envelope(descriptor, clamped)
            phi = model["bias"] + model["amplitude"] * envelope * np.cos(
                TWO_PI * frequency * clamped
            )
            phi_values[index] = phi
            ej_value = ej_from_phi(model["ej0_ghz"], phi)
            values = coefficient_values(model["ec_ghz"], ej_value)
            samples[:, index] += values - model["base_coefficients"]
    return samples, [float(value) for value in phi_values]


def build() -> dict:
    rwa_qubit = copied_qubit(include_flux=False)
    flux_qubit = copied_qubit(include_flux=True)
    calibration = {"frame": "rotating", "qubits": {"Q01": rwa_qubit}}
    flux_calibration = {"frame": "rotating", "qubits": {"Q01": flux_qubit}}
    program = "ERST Q01\nB Q01\nM Q01\n"

    levels = rwa_qubit["resonator"]["levels"]
    dim = 3 * levels
    e_rst = rwa_qubit["rst"]["e_rst"]
    time_points = time_points_for([(e_rst, 0.0)], 0.05)
    drive = TWO_PI * e_rst["effective_coupling_ghz"] * exchange_matrix(levels)
    drive_samples = sample_pulse(e_rst, 0.0, time_points)
    collapse = collapse_matrix(levels, rwa_qubit["resonator"]["kappa_per_ns"])
    rwa_g0 = integrate_density(
        np.zeros((dim, dim), dtype=complex),
        [drive],
        collapse,
        drive_samples,
        time_points,
        initial_index=product_index(levels, 0, 0),
    )
    rwa_e0 = integrate_density(
        np.zeros((dim, dim), dtype=complex),
        [drive],
        collapse,
        drive_samples,
        time_points,
        initial_index=product_index(levels, 1, 0),
    )

    model = transmon_model(flux_qubit)
    flux_er = flux_qubit["rst"]["e_rst"]
    flux_time_points = time_points_for([(flux_er, 0.0)], 0.05)
    flux_drive_samples, phi_values = flux_samples(
        model, flux_qubit, flux_er, flux_time_points
    )
    flux_g0 = integrate_density(
        model["static_local"],
        model["flux_operators"],
        model["collapse"],
        flux_drive_samples,
        flux_time_points,
        initial_index=product_index(levels, 0, 0),
    )
    flux_e0 = integrate_density(
        model["static_local"],
        model["flux_operators"],
        model["collapse"],
        flux_drive_samples,
        flux_time_points,
        initial_index=product_index(levels, 1, 0),
    )

    rejection_calibrations = {
        "primary": copy.deepcopy(calibration),
        "missing_rst": {
            "frame": "rotating",
            "qubits": {
                "Q01": {
                    **copy.deepcopy(rwa_qubit),
                    "rst": None,
                }
            },
        },
        "missing_resonator": {
            "frame": "rotating",
            "qubits": {
                "Q01": {
                    **copy.deepcopy(rwa_qubit),
                    "resonator": None,
                }
            },
        },
        "lab_frame": {
            "frame": "lab",
            "qubits": {"Q01": copy.deepcopy(rwa_qubit)},
        },
    }
    rejections = [
        {
            "name": "missing_rst",
            "calibration": "missing_rst",
            "program": "ERST Q01\n",
            "error_contains": ["missing calibration field \"rst\"", "ERST"],
        },
        {
            "name": "missing_resonator",
            "calibration": "missing_resonator",
            "program": "ERST Q01\n",
            "error_contains": ["missing calibration field \"resonator\""],
        },
        {
            "name": "erst_and_lru_same_block",
            "calibration": "primary",
            "program": "LRU Q01\nERST Q01\n",
            "error_contains": [
                "line 2",
                "only one LRU/RST instruction is allowed in a block",
            ],
        },
        {
            "name": "erst_overlap_idle",
            "calibration": "primary",
            "program": "I Q01 1.0\nERST Q01\n",
            "error_contains": [
                "line 2",
                "LRU/RST cannot overlap another instruction on qubit Q01",
            ],
        },
        {
            "name": "erst_with_ordinary_gate",
            "calibration": "primary",
            "program": "X Q01\nB Q01\nERST Q01\n",
            "error_contains": ["ordinary gate", "not modeled"],
        },
        {
            "name": "erst_after_measurement",
            "calibration": "primary",
            "program": "M Q01\nERST Q01\n",
            "error_contains": ["after terminal measurement"],
        },
        {
            "name": "lab_frame",
            "calibration": "lab_frame",
            "program": "ERST Q01\n",
            "error_contains": ["frame=lab", "not supported"],
        },
    ]

    return {
        "schema": "suqu.p141_erst.v1",
        "provenance": trusted_provenance(
            "NumPy/SciPy first-principles qutrit x resonator exchange "
            "operator, Lindblad density-matrix integration, and independent "
            "flux-modulated transmon workspace projection for standalone "
            "ERST lowering."
        ),
        "tolerance": 2.0e-5,
        "calibration": calibration,
        "flux_calibration": flux_calibration,
        "program": program,
        "schedule": {
            "program": "ERST Q01\n",
            "block_durations_ns": [float(e_rst["duration_ns"])],
            "total_duration_ns": float(e_rst["duration_ns"]),
            "events": [
                {
                    "channel": "qubit Q01",
                    "end_ns": float(e_rst["duration_ns"]),
                    "idle_after_ns": 0.0,
                    "kind": "Erst",
                    "line": 1,
                    "pulse_duration_ns": float(e_rst["duration_ns"]),
                    "start_ns": 0.0,
                }
            ],
        },
        "rwa": {
            "levels": levels,
            "dim": dim,
            "initial_g0_index": product_index(levels, 0, 0),
            "initial_e0_index": product_index(levels, 1, 0),
            "time_points": [float(value) for value in time_points],
            "static_hamiltonian_sparse": [],
            "drive_operators_sparse": [sparse_entries(drive)],
            "drive_samples": [[float(value) for value in drive_samples]],
            "collapse_operator_sparse": sparse_entries(collapse),
            "expected_final_density_g0": encode_matrix(rwa_g0),
            "expected_final_density_e0": encode_matrix(rwa_e0),
            "expected_measurements_g0": measurement_probabilities(rwa_g0, levels),
            "expected_measurements_e0": measurement_probabilities(rwa_e0, levels),
        },
        "flux": {
            "levels": levels,
            "dim": dim,
            "workspace_dim": WORKSPACE,
            "initial_g0_index": product_index(levels, 0, 0),
            "initial_e0_index": product_index(levels, 1, 0),
            "time_points": [float(value) for value in flux_time_points],
            "drive_operators_sparse": [
                sparse_entries(op) for op in model["flux_operators"]
            ],
            "static_hamiltonian_sparse": sparse_entries(model["static_local"]),
            "collapse_operator_sparse": sparse_entries(model["collapse"]),
            "drive_samples": [
                [float(value) for value in row] for row in flux_drive_samples
            ],
            "phi_samples": phi_values,
            "expected_final_density_g0": encode_matrix(flux_g0),
            "expected_final_density_e0": encode_matrix(flux_e0),
            "expected_measurements_g0": measurement_probabilities(flux_g0, levels),
            "expected_measurements_e0": measurement_probabilities(flux_e0, levels),
        },
        "rejection_calibrations": rejection_calibrations,
        "rejections": rejections,
    }


def _normalise_qubit_fields(calibration: dict) -> None:
    for qubit in calibration["qubits"].values():
        if qubit.get("resonator") is None:
            qubit.pop("resonator", None)
        if qubit.get("rst") is None:
            qubit.pop("rst", None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=FIXTURE)
    args = parser.parse_args()
    payload = build()
    _normalise_qubit_fields(payload["calibration"])
    _normalise_qubit_fields(payload["flux_calibration"])
    for calibration in payload["rejection_calibrations"].values():
        _normalise_qubit_fields(calibration)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.check:
        existing = args.output.read_text()
        if existing != text:
            raise SystemExit(
                f"{args.output} is not reproducible from {Path(__file__).name}"
            )
        print(f"checked {args.output}")
    else:
        args.output.write_text(text)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
