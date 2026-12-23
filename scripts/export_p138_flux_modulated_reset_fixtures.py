#!/usr/bin/env python3
"""Export independent full flux-modulated transmon-resonator fixtures (P138).

The expected matrices, sampled drive coefficients, and final density matrix
are computed from first principles with NumPy/SciPy in the IR v1 tensor
convention.  The fixture also includes the unchanged default effective-RWA
model as a backward-compatibility check and strict rejection cases.  No
compiler or engine output is used as a golden value.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT / "scripts"))
from fixture_provenance import trusted_provenance  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "p138_flux_modulated_reset.json"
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


def complex_list(matrix: np.ndarray) -> list[list[dict[str, float]]]:
    return [
        [
            {"re": float(complex(value).real), "im": float(complex(value).imag)}
            for value in row
        ]
        for row in matrix
    ]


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
    # Match the compiler's deterministic eigenvector gauge.
    for col in range(vectors.shape[1]):
        pivot = int(np.argmax(np.abs(vectors[:, col])))
        if vectors[pivot, col] < 0.0:
            vectors[:, col] = -vectors[:, col]
    return values, vectors


def transmon_model(qubit: dict):
    flux = qubit["flux_modulation"]
    resonator = qubit["resonator"]
    ec_ghz = float(flux["ec_ghz"])
    ej0_ghz = float(flux["ej0_ghz"])
    bias = float(flux["flux_bias_phi0"])
    amplitude = float(flux["modulation_amplitude_phi0"])
    ej_bias = ej_from_phi(ej0_ghz, bias)
    workspace = WORKSPACE
    annihilation = fock_annihilation(workspace)
    creation = annihilation.T
    phase = annihilation + creation
    number = np.diag(np.arange(workspace, dtype=float))
    raw_operators = [
        number,
        real_power(phase, 4),
        real_power(phase, 6),
        real_power(phase, 8),
    ]
    base_coefficients = coefficient_values(ec_ghz, ej_bias)
    static_workspace = np.zeros((workspace, workspace), dtype=float)
    for coefficient, operator in zip(base_coefficients, raw_operators):
        static_workspace += coefficient * operator
    eigenvalues, vectors = sorted_symmetric_eigenvectors(static_workspace)
    projected = [
        np.array(
            [
                [
                    sum(
                        vectors[p, i] * op[p, q] * vectors[q, j]
                        for p in range(workspace)
                        for q in range(workspace)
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
                    for p in range(workspace)
                    for q in range(workspace)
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
    transmon_static = sum(
        base_coefficients[k] * projected[k] for k in range(4)
    )
    transmon_local = lift_q(transmon_static.astype(complex))
    resonator_h = TWO_PI * resonator["frequency_ghz"] * lift_r(resonator_diag)
    free_local = transmon_local + resonator_h
    coupling = (
        TWO_PI
        * resonator["coupling_ghz"]
        * np.kron(2.0 * charge, phase_r)
    )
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
        "transmon_energies_rad": eigenvalues,
    }


def pulse_sideband(qubit: dict, kind: str) -> dict:
    if kind == "f_lru":
        if "lru" in qubit and "rst" not in qubit:
            return qubit["lru"]
        return qubit["rst"]["f_lru"]
    return qubit["rst"]["e_rst"]


def pulse_envelope(pulse: dict, local_time: float) -> float:
    duration = float(pulse["duration_ns"])
    padding = float(pulse.get("padding_ns", 0.0))
    if local_time < 0.0 or local_time > duration:
        return 0.0
    active = duration - 2.0 * padding
    active_time = local_time - padding
    if active_time < 0.0 or active_time > active:
        return 0.0
    shape = pulse.get("shape", "table")
    if shape != "table":
        raise ValueError("fixture exporter supports table pulses only")
    points = pulse["points"]
    if active_time <= points[0][0]:
        return float(points[0][1])
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        if active_time <= t1:
            frac = 0.0 if t1 == t0 else (active_time - t0) / (t1 - t0)
            return float(v0) + frac * float(v1 - v0)
    return float(points[-1][1])


def sample_pulse_global(pulse: dict, global_start: float,
                        time_points: np.ndarray) -> np.ndarray:
    values = np.zeros(len(time_points), dtype=float)
    duration = float(pulse["duration_ns"])
    tol = 1.0e-9 * max(1.0, duration)
    for index, time_ns in enumerate(time_points):
        local = float(time_ns - global_start)
        if -tol <= local <= duration + tol:
            clamped = min(max(local, 0.0), duration)
            values[index] = pulse_envelope(pulse, clamped)
    return values


def build_time_points(pulses: list[tuple[dict, float]],
                      sample_dt: float) -> np.ndarray:
    times: list[float] = []
    for pulse, global_start in pulses:
        duration = float(pulse["duration_ns"])
        dt = min(sample_dt, duration / 20.0)
        count = int(round(duration / dt)) + 1
        for index in range(count):
            times.append(global_start + index * dt)
    return np.unique(np.round(np.array(times, dtype=float), 12))


def flux_samples(model: dict, qubit: dict, pulse_specs: list[tuple[str, float]],
                 time_points: np.ndarray) -> tuple[np.ndarray, list[float]]:
    samples = np.zeros((4, len(time_points)), dtype=float)
    phi_values = np.full(len(time_points), model["bias"], dtype=float)
    for kind, global_start in pulse_specs:
        pulse = pulse_sideband(qubit, kind)
        duration = float(pulse["duration_ns"])
        tol = 1.0e-9 * max(1.0, duration)
        frequency = float(pulse["frequency_ghz"])
        for index, time_ns in enumerate(time_points):
            local = float(time_ns - global_start)
            if -tol <= local <= duration + tol:
                clamped = min(max(local, 0.0), duration)
                envelope = pulse_envelope(pulse, clamped)
                phi = (
                    model["bias"]
                    + model["amplitude"]
                    * envelope
                    * np.cos(TWO_PI * frequency * clamped)
                )
                phi_values[index] = phi
                ej_value = ej_from_phi(model["ej0_ghz"], phi)
                values = coefficient_values(model["ec_ghz"], ej_value)
                samples[:, index] += values - model["base_coefficients"]
    return samples, [float(v) for v in phi_values]


def integrate_density(static_local: np.ndarray, flux_operators: list[np.ndarray],
                      collapse: np.ndarray, drive_samples: np.ndarray,
                      time_points: np.ndarray) -> np.ndarray:
    dim = static_local.shape[0]
    initial = np.zeros(dim, dtype=complex)
    initial[0] = 1.0
    rho0_vec = np.outer(initial, initial.conj()).reshape(-1)

    def hamiltonian_at(time: float) -> np.ndarray:
        h = static_local.astype(complex).copy()
        for k in range(drive_samples.shape[0]):
            coeff = float(np.interp(time, time_points, drive_samples[k]))
            if coeff != 0.0:
                h = h + coeff * flux_operators[k]
        return h

    l_dag_l = collapse.conj().T @ collapse

    def rhs(_time: float, y: np.ndarray) -> np.ndarray:
        rho = y.reshape(dim, dim)
        h = hamiltonian_at(_time)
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


def copied_qubit(include_flux: bool) -> dict:
    pulse = {
        "duration_ns": 0.5,
        "padding_ns": 0.05,
        "shape": "table",
        "points": [[0.0, 1.0], [0.4, 1.0]],
    }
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
        "lru": {
            **pulse,
            "frequency_ghz": 1.82,
            "effective_coupling_ghz": 0.03,
        },
        "rst": {
            "f_lru": {
                **pulse,
                "frequency_ghz": 1.82,
                "effective_coupling_ghz": 0.03,
            },
            "e_rst": {
                **pulse,
                "frequency_ghz": 1.57,
                "effective_coupling_ghz": 0.03,
            },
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


def build() -> dict:
    base = json.loads(
        (ROOT / "tests" / "fixtures" / "p136_reset_physics.json").read_text()
    )["calibration"]["qubits"]["Q01"]
    del base
    flux_qubit = copied_qubit(include_flux=True)
    calibration = {"frame": "rotating", "qubits": {"Q01": flux_qubit}}
    default_qubit = copied_qubit(include_flux=False)
    default_calibration = {
        "frame": "rotating",
        "qubits": {"Q01": default_qubit},
    }

    program = "LRU Q01\nB Q01\nM Q01\n"
    model = transmon_model(flux_qubit)
    pulse = flux_qubit["lru"]
    global_start = 0.0
    time_points = build_time_points([(pulse, global_start)], 0.05)
    samples, phi_values = flux_samples(
        model, flux_qubit, [("f_lru", global_start)], time_points
    )
    final_density = integrate_density(
        model["static_local"],
        model["flux_operators"],
        model["collapse"],
        samples,
        time_points,
    )
    # Default RWA model in the same fixture.
    levels = default_qubit["resonator"]["levels"]
    dim = 3 * levels
    coupling_exchange = np.zeros((dim, dim), dtype=complex)
    for q_level, r_level in [(2, 0), (1, 0)]:
        pass
    # f_lru exchange: |2,0> <-> |1,1> in qutrit x resonator indexing q*L+r.
    idx_20 = 2 * levels + 0
    idx_11 = 1 * levels + 1
    idx_10 = 1 * levels + 0
    idx_01 = 0 * levels + 1
    coupling_exchange[idx_20, idx_11] = 1.0
    coupling_exchange[idx_11, idx_20] = 1.0
    coupling_exchange[idx_10, idx_01] = 1.0
    coupling_exchange[idx_01, idx_10] = 1.0
    # f_lru exchange includes only |2,0> <-> |1,1> in the qcis_sideband
    # coupling convention; see operator normalization in docs.
    f_lru_exchange = np.zeros((dim, dim), dtype=complex)
    f_lru_exchange[2 * levels + 0, 1 * levels + 1] = 1.0
    f_lru_exchange[1 * levels + 1, 2 * levels + 0] = 1.0
    default_drive = TWO_PI * default_qubit["lru"]["effective_coupling_ghz"] * f_lru_exchange
    default_samples = sample_pulse_global(pulse, global_start, time_points)

    rejection_calibrations = {
        "missing_resonator": {
            "frame": "rotating",
            "qubits": {
                "Q01": {
                    **copy.deepcopy(flux_qubit),
                    "resonator": None,
                }
            },
        },
        "bad_ec": {
            "frame": "rotating",
            "qubits": {
                "Q01": {
                    **copy.deepcopy(flux_qubit),
                    "flux_modulation": {
                        **flux_qubit["flux_modulation"],
                        "ec_ghz": 0.0,
                    },
                }
            },
        },
        "bad_bias_node": {
            "frame": "rotating",
            "qubits": {
                "Q01": {
                    **copy.deepcopy(flux_qubit),
                    "flux_modulation": {
                        **flux_qubit["flux_modulation"],
                        "flux_bias_phi0": 0.5,
                    },
                }
            },
        },
        "runtime_node": {
            "frame": "rotating",
            "qubits": {
                "Q01": {
                    **copy.deepcopy(flux_qubit),
                    "lru": {
                        **copy.deepcopy(flux_qubit["lru"]),
                        "frequency_ghz": 20.0,
                    },
                    "flux_modulation": {
                        **flux_qubit["flux_modulation"],
                        "flux_bias_phi0": 0.45,
                        "modulation_amplitude_phi0": 0.05,
                    },
                }
            },
        },
    }
    rejections = [
        {
            "name": "missing_resonator",
            "calibration": "missing_resonator",
            "program": program,
            "error_contains": ["resonator"],
        },
        {
            "name": "bad_ec",
            "calibration": "bad_ec",
            "program": program,
            "error_contains": ["flux_modulation.ec_ghz", "positive"],
        },
        {
            "name": "bad_bias_node",
            "calibration": "bad_bias_node",
            "program": program,
            "error_contains": ["Josephson node", "flux_bias_phi0"],
        },
        {
            "name": "runtime_node",
            "calibration": "runtime_node",
            "program": program,
            "error_contains": ["Josephson node", "flux modulation"],
        },
    ]

    return {
        "schema": "suqu.p138_flux_modulated_reset.v1",
        "provenance": trusted_provenance(
            "NumPy/SciPy first-principles transmon workspace projection, "
            "qutrit x resonator product operators, linearly interpolated "
            "sampled flux drives, and independent density-matrix integration."
        ),
        "tolerance": 2.0e-5,
        "calibration": calibration,
        "default_calibration": default_calibration,
        "program": program,
        "flux_model": {
            "levels": model["levels"],
            "dim": model["dim"],
            "workspace_dim": WORKSPACE,
            "transmon_energies_rad": [
                float(value) for value in model["transmon_energies_rad"]
            ],
            "base_coefficients": [
                float(value) for value in model["base_coefficients"]
            ],
            "static_hamiltonian_sparse": sparse_entries(model["static_local"]),
            "free_hamiltonian_sparse": sparse_entries(model["free_local"]),
            "flux_operators_sparse": [
                sparse_entries(op) for op in model["flux_operators"]
            ],
            "drive_operators_sparse": [
                sparse_entries(op) for op in model["flux_operators"]
            ],
            "collapse_operator_sparse": sparse_entries(model["collapse"]),
            "time_points": [float(value) for value in time_points],
            "flux_samples": [
                [float(value) for value in row] for row in samples
            ],
            "phi_samples": phi_values,
            "expected_final_density": complex_list(final_density),
            "expected_final_density_sparse": sparse_entries(final_density),
            "expected_measurements": {
                "measurement_Q01_0": float(
                    sum(
                        final_density[r, r].real
                        for r in range(levels)
                    )
                ),
                "measurement_Q01_1": float(
                    sum(
                        final_density[levels + r, levels + r].real
                        for r in range(levels)
                    )
                ),
            },
        },
        "default_model": {
            "dim": dim,
            "static_hamiltonian_sparse": [],
            "drive_operator_sparse": sparse_entries(default_drive),
            "drive_samples": [float(value) for value in default_samples],
            "time_points": [float(value) for value in time_points],
        },
        "rejection_calibrations": rejection_calibrations,
        "rejections": rejections,
    }


def _normalise_qubit_fields(calibration: dict) -> None:
    for qubit in calibration["qubits"].values():
        if qubit.get("resonator") is None:
            qubit.pop("resonator", None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=FIXTURE)
    args = parser.parse_args()
    payload = build()
    _normalise_qubit_fields(payload["calibration"])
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
