#!/usr/bin/env python3
"""Export independent NumPy/SciPy fixtures for the P106 AshN effective model.

The effective two-qubit rotating-frame Hamiltonian (Nature Physics 2025, AshN)
is pinned as

    H/(hbar) = Delta (ZI + IZ)/2 + g (XX + YY)/2
               + Omega1 XI/2 + Omega2 IX/2

with angular Hamiltonian/control units 2*pi*GHz (rad/ns), durations in ns,
tensor order qubit 0 left (x) qubit 1 right, and physical Schrodinger
evolution U(tau) = exp(-i H tau).  All reference propagators are computed with
SciPy ``expm`` or high-accuracy DOP853 integration of the lab-frame
time-dependent Hamiltonian.  No pysuqu, QuTiP, or project engine output is
used.  The independent NumPy/SciPy KAK extractor from the P104 exporter is
reused only to report exact Weyl coordinates for the generated propagators.

Coverage:
  * conventions and conversion helpers;
  * effective Hamiltonians for representative controls;
  * B gate at Omega1/g = 2.238 and a scaled g*tau = pi/2 calibration pair;
  * representative Table 1 theory control points (all ten listed gates);
  * lab-frame direct integration versus rotating-frame transformation;
  * truncation/leakage assumptions and rejection cases for invalid controls
    and unsupported truncations.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fixture_provenance import trusted_provenance  # noqa: E402
from export_p104_kak_fixtures import reference_decompose  # noqa: E402

PI = float(np.pi)
I2 = np.eye(2, dtype=complex)
X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)

ZI = np.kron(Z, I2)
IZ = np.kron(I2, Z)
XX = np.kron(X, X)
YY = np.kron(Y, Y)
XI = np.kron(X, I2)
IX = np.kron(I2, X)
YI = np.kron(Y, I2)
IY = np.kron(I2, Y)
ZZ_SUM = ZI + IZ

B_RATIO = 2.238
B_WEYL_TARGET = (PI / 4.0, PI / 8.0, 0.0)
B_EXCHANGE_MHZ = 6.25
B_DURATION_NS = 40.0


def cjson(value: complex) -> dict:
    return {"re": float(np.real(value)), "im": float(np.imag(value))}


def json_matrix(matrix: np.ndarray) -> list:
    return [
        [cjson(matrix[row, col]) for col in range(matrix.shape[1])]
        for row in range(matrix.shape[0])
    ]


def angular_from_mhz(mhz: float) -> float:
    """Cyclic MHz -> angular 2*pi*GHz (rad/ns)."""
    return 2.0 * PI * mhz * 1.0e-3


def controls_to_angular(controls: dict) -> dict:
    return {
        "detuning": angular_from_mhz(controls["detuning_over_2pi_mhz"]),
        "exchange": angular_from_mhz(controls["exchange_over_2pi_mhz"]),
        "omega1": angular_from_mhz(controls["omega1_over_2pi_mhz"]),
        "omega2": angular_from_mhz(controls["omega2_over_2pi_mhz"]),
        "duration_ns": float(controls["duration_ns"]),
    }


def rotating_hamiltonian(controls: dict) -> np.ndarray:
    c = controls_to_angular(controls)
    return (
        c["detuning"] * ZZ_SUM / 2.0
        + c["exchange"] * (XX + YY) / 2.0
        + c["omega1"] * XI / 2.0
        + c["omega2"] * IX / 2.0
    )


def rotating_propagator(controls: dict) -> np.ndarray:
    c = controls_to_angular(controls)
    return expm(-1.0j * rotating_hamiltonian(controls) * c["duration_ns"])


def lab_hamiltonian_at(controls: dict, carrier_angular: float, time_ns: float) -> np.ndarray:
    c = controls_to_angular(controls)
    theta = carrier_angular * time_ns
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    return (
        (carrier_angular + c["detuning"]) * ZZ_SUM / 2.0
        + c["exchange"] * (XX + YY) / 2.0
        + c["omega1"] * (cos_t * XI + sin_t * YI) / 2.0
        + c["omega2"] * (cos_t * IX + sin_t * IY) / 2.0
    )


def lab_propagator_reference(
    controls: dict, carrier_over_2pi_ghz: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (direct_integration, R*U_rot, max_abs_agreement_error)."""
    carrier_angular = 2.0 * PI * carrier_over_2pi_ghz
    duration = float(controls["duration_ns"])
    u_rot = rotating_propagator(controls)
    transform = expm(-1.0j * carrier_angular * duration * ZZ_SUM / 2.0)
    u_from_rotating = transform @ u_rot

    def rhs(time_ns: float, flat: np.ndarray) -> np.ndarray:
        state = flat.reshape((4, 4))
        derivative = -1.0j * lab_hamiltonian_at(controls, carrier_angular, time_ns) @ state
        return derivative.reshape(-1)

    period = 2.0 * PI / abs(carrier_angular) if carrier_angular != 0.0 else duration
    max_step = min(duration / 100.0, period / 32.0)
    solution = solve_ivp(
        rhs,
        (0.0, duration),
        np.eye(4, dtype=complex).reshape(-1),
        method="DOP853",
        t_eval=[duration],
        rtol=1e-12,
        atol=1e-14,
        max_step=max_step,
    )
    if not solution.success:
        raise RuntimeError(f"lab reference integration failed: {solution.message}")
    u_direct = solution.y[:, -1].reshape((4, 4))
    error = float(np.max(np.abs(u_direct - u_from_rotating)))
    return u_direct, u_from_rotating, error


def control_case(name: str, controls: dict, extra: dict | None = None) -> dict:
    propagator = rotating_propagator(controls)
    a, b, c, reconstruction_error = reference_decompose(propagator)
    entry = {
        "name": name,
        "controls": controls,
        "propagator": json_matrix(propagator),
        "weyl_reference": [float(a), float(b), float(c)],
        "reference_reconstruction_error": float(reconstruction_error),
    }
    if extra:
        entry.update(extra)
    return entry


def table_controls() -> list[dict]:
    # Table 1 theoretical columns from the AshN paper, with g/2pi = 6.25 MHz.
    rows = [
        ("sqrt_iswap", (PI / 8, PI / 8, 0.0), 20.0, 0.0, 0.0, 0.0),
        ("iswap", (PI / 4, PI / 4, 0.0), 40.0, 0.0, 0.0, 0.0),
        ("swap1_4", (PI / 16, PI / 16, PI / 16), 70.0, 10.92, 1.93, 0.0),
        ("sqrt_swap", (PI / 8, PI / 8, PI / 8), 60.0, 4.62, 10.83, 0.0),
        ("swap", (PI / 4, PI / 4, PI / 4), 60.0, 13.18, 13.18, 9.55),
        ("cv", (PI / 8, 0.0, 0.0), 60.0, 15.45, 0.0, 0.0),
        ("cnot", (PI / 4, 0.0, 0.0), 40.0, 24.21, 0.0, 0.0),
        ("b_table_theory", (PI / 4, PI / 8, 0.0), 40.0, 13.99, 0.0, 0.0),
        ("ecp_dag", (PI / 4, PI / 8, -PI / 8), 40.0, 12.10, 12.10, 0.0),
        ("qft", (PI / 4, PI / 4, PI / 8), 50.0, 12.42, 12.42, 15.98),
    ]
    cases = []
    for name, paper_weyl, duration_ns, omega1, omega2, detuning in rows:
        controls = {
            "detuning_over_2pi_mhz": float(detuning),
            "exchange_over_2pi_mhz": B_EXCHANGE_MHZ,
            "omega1_over_2pi_mhz": float(omega1),
            "omega2_over_2pi_mhz": float(omega2),
            "duration_ns": float(duration_ns),
        }
        cases.append(
            control_case(
                name,
                controls,
                {"paper_weyl": [float(value) for value in paper_weyl]},
            )
        )
    return cases


def build_fixture() -> dict:
    b_reference_controls = {
        "detuning_over_2pi_mhz": 0.0,
        "exchange_over_2pi_mhz": B_EXCHANGE_MHZ,
        "omega1_over_2pi_mhz": B_RATIO * B_EXCHANGE_MHZ,
        "omega2_over_2pi_mhz": 0.0,
        "duration_ns": B_DURATION_NS,
    }
    b_scaled_controls = {
        "detuning_over_2pi_mhz": 0.0,
        "exchange_over_2pi_mhz": 5.0,
        "omega1_over_2pi_mhz": B_RATIO * 5.0,
        "omega2_over_2pi_mhz": 0.0,
        "duration_ns": 50.0,
    }
    b_cases = []
    for name, controls in (
        ("b_paper_ratio", b_reference_controls),
        ("b_scaled_g_tau", b_scaled_controls),
    ):
        propagator = rotating_propagator(controls)
        a, b, c, reconstruction_error = reference_decompose(propagator)
        deviation = max(
            abs(a - B_WEYL_TARGET[0]),
            abs(b - B_WEYL_TARGET[1]),
            abs(c - B_WEYL_TARGET[2]),
        )
        b_cases.append(
            {
                "name": name,
                "controls": controls,
                "propagator": json_matrix(propagator),
                "weyl_reference": [float(a), float(b), float(c)],
                "weyl_deviation_from_target": float(deviation),
                "reference_reconstruction_error": float(reconstruction_error),
            }
        )
    b_scaled_difference = float(
        np.max(
            np.abs(
                rotating_propagator(b_reference_controls)
                - rotating_propagator(b_scaled_controls)
            )
        )
    )

    generic_controls = {
        "detuning_over_2pi_mhz": 5.0,
        "exchange_over_2pi_mhz": 6.25,
        "omega1_over_2pi_mhz": 10.0,
        "omega2_over_2pi_mhz": 8.0,
        "duration_ns": 30.0,
    }
    hamiltonian_samples = []
    for name, controls in (
        ("b_reference", b_reference_controls),
        ("generic_all_terms", generic_controls),
    ):
        hamiltonian_samples.append(
            {
                "name": name,
                "controls": controls,
                "matrix": json_matrix(rotating_hamiltonian(controls)),
            }
        )

    lab_cases = []
    for name, controls, carrier_ghz in (
        ("b_lab", b_reference_controls, 0.10),
        ("generic_lab", generic_controls, 0.08),
    ):
        u_direct, u_from_rotating, agreement_error = lab_propagator_reference(
            controls, carrier_ghz
        )
        carrier_angular = 2.0 * PI * carrier_ghz
        duration = float(controls["duration_ns"])
        sample_times = [0.0, duration / 2.0, duration]
        lab_cases.append(
            {
                "name": name,
                "controls": controls,
                "carrier_over_2pi_ghz": float(carrier_ghz),
                "rotating_propagator": json_matrix(rotating_propagator(controls)),
                "lab_propagator": json_matrix(u_direct),
                "lab_from_rotating": json_matrix(u_from_rotating),
                "agreement_error": float(agreement_error),
                "lab_hamiltonian_samples": [
                    {
                        "time_ns": float(time_ns),
                        "matrix": json_matrix(
                            lab_hamiltonian_at(controls, carrier_angular, time_ns)
                        ),
                    }
                    for time_ns in sample_times
                ],
            }
        )

    rejections = [
        {
            "name": "unsupported_truncation_3_2",
            "kind": "levels",
            "q0": 3,
            "q1": 2,
            "message": "unsupported truncation",
        },
        {
            "name": "unsupported_truncation_1_2",
            "kind": "levels",
            "q0": 1,
            "q1": 2,
            "message": "unsupported truncation",
        },
        {
            "name": "zero_exchange",
            "kind": "controls",
            "controls": {
                "detuning_over_2pi_mhz": 0.0,
                "exchange_over_2pi_mhz": 0.0,
                "omega1_over_2pi_mhz": 0.0,
                "omega2_over_2pi_mhz": 0.0,
                "duration_ns": 40.0,
            },
            "message": "exchange must be positive",
        },
        {
            "name": "negative_duration",
            "kind": "controls",
            "controls": {
                "detuning_over_2pi_mhz": 0.0,
                "exchange_over_2pi_mhz": B_EXCHANGE_MHZ,
                "omega1_over_2pi_mhz": 0.0,
                "omega2_over_2pi_mhz": 0.0,
                "duration_ns": -10.0,
            },
            "message": "duration_ns must be positive",
        },
        {
            "name": "b_wrong_g_tau",
            "kind": "b_point",
            "controls": {
                "detuning_over_2pi_mhz": 0.0,
                "exchange_over_2pi_mhz": B_EXCHANGE_MHZ,
                "omega1_over_2pi_mhz": B_RATIO * B_EXCHANGE_MHZ,
                "omega2_over_2pi_mhz": 0.0,
                "duration_ns": 20.0,
            },
            "message": "exchange * duration_ns = pi/2",
        },
        {
            "name": "b_wrong_ratio",
            "kind": "b_point",
            "controls": {
                "detuning_over_2pi_mhz": 0.0,
                "exchange_over_2pi_mhz": B_EXCHANGE_MHZ,
                "omega1_over_2pi_mhz": B_EXCHANGE_MHZ,
                "omega2_over_2pi_mhz": 0.0,
                "duration_ns": B_DURATION_NS,
            },
            "message": "omega1 / exchange = 2.238",
        },
        {
            "name": "b_nonzero_omega2",
            "kind": "b_point",
            "controls": {
                "detuning_over_2pi_mhz": 0.0,
                "exchange_over_2pi_mhz": B_EXCHANGE_MHZ,
                "omega1_over_2pi_mhz": B_RATIO * B_EXCHANGE_MHZ,
                "omega2_over_2pi_mhz": 0.625,
                "duration_ns": B_DURATION_NS,
            },
            "message": "omega2 = 0",
        },
        {
            "name": "b_nonzero_detuning",
            "kind": "b_point",
            "controls": {
                "detuning_over_2pi_mhz": 0.625,
                "exchange_over_2pi_mhz": B_EXCHANGE_MHZ,
                "omega1_over_2pi_mhz": B_RATIO * B_EXCHANGE_MHZ,
                "omega2_over_2pi_mhz": 0.0,
                "duration_ns": B_DURATION_NS,
            },
            "message": "detuning = 0",
        },
    ]

    return {
        "schema": "suqu.ashn.v1",
        "provenance": trusted_provenance(
            "independent NumPy/SciPy expm effective propagators and DOP853 lab-frame integration; "
            "reused independent P104 NumPy/SciPy KAK extractor for Weyl coordinates"
        ),
        "tolerance": {"absolute": 1e-10, "relative": 1e-10},
        "model_tolerances": {
            "hamiltonian_abs": 1e-12,
            "propagator_abs": 1e-10,
            "weyl_coord_abs": 1e-6,
            "weyl_reconstruction_abs": 1e-8,
            "lab_propagator_abs": 1e-9,
            "b_weyl_target_abs": 3e-4,
            "table_paper_weyl_abs": 5e-4,
        },
        "conventions": {
            "hamiltonian": "Delta (ZI+IZ)/2 + g (XX+YY)/2 + Omega1 XI/2 + Omega2 IX/2",
            "angular_units": "2*pi*GHz (rad/ns)",
            "cyclic_conversion": "omega_angular = 2*pi*f_GHz = 2*pi*1e-3*f_MHz",
            "time_unit": "ns",
            "tensor_order": "qubit0_left_tensor_qubit1_right",
            "basis_order": ["00", "01", "10", "11"],
            "pauli": {
                "I": [[1, 0], [0, 1]],
                "X": [[0, 1], [1, 0]],
                "Y": [[0, "-i"], ["i", 0]],
                "Z": [[1, 0], [0, -1]],
            },
            "evolution": "U(tau) = exp(-i H tau)",
            "weyl_core": "U_W(a,b,c) = exp(+i (a XX + b YY + c ZZ))",
            "kak_form": "lambda (K1 kron K2) U_W (K3 kron K4), lambda in {1, i}",
            "weyl_chamber": "pi/4 >= a >= b >= |c|, signed c; tie-break prefers larger c",
            "lab_frame_relation": "U_lab(tau) = exp(-i omega_d tau (ZI+IZ)/2) U_rot(tau)",
            "leakage_treatment": "none: effective 4x4 computational-subspace model",
        },
        "b_gate": {
            "omega_over_exchange": B_RATIO,
            "weyl_target": list(B_WEYL_TARGET),
            "angle_g_tau": PI / 2.0,
            "control_ratio_tolerance": 1e-3,
            "angle_tolerance": 1e-6,
            "zero_tolerance": 1e-9,
            "paper_reference": {
                "exchange_over_2pi_mhz": B_EXCHANGE_MHZ,
                "duration_ns": B_DURATION_NS,
                "omega1_over_2pi_theory_mhz": 13.99,
                "omega1_over_2pi_exp_mhz": 18.60,
            },
            "scaled_case_abs_difference": b_scaled_difference,
            "cases": b_cases,
        },
        "hamiltonian_samples": hamiltonian_samples,
        "table_controls": table_controls(),
        "laboratory": {
            "relation": "U_lab(tau) = exp(-i omega_d tau (ZI+IZ)/2) U_rot(tau)",
            "agreement_tolerance": 1e-9,
            "cases": lab_cases,
        },
        "truncation": {
            "supported_levels": [2, 2],
            "hilbert_dimension": 4,
            "leakage_treatment": (
                "The AshN effective equation (1) is exactly two levels per qubit "
                "(4x4 computational subspace); it has no leakage variables. "
                "Transmon levels >=3 require a later physical model and are "
                "rejected rather than silently projected."
            ),
            "unsupported_examples": [[3, 2], [2, 3], [1, 1]],
        },
        "rejections": rejections,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = args.output or (
        Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "ashn_v1.json"
    )
    fixture = build_fixture()
    text = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    if args.check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit(f"ashn fixture drift: {output}")
        print(f"ashn v1 fixture check OK: {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
