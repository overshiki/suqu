#!/usr/bin/env python3
"""Export independent Lindblad/open-system evolution references.

Validates the Suqu engine's Lindblad integrator against:
  - closed-form T1/T2 decay for time-independent Hamiltonians, and
  - a high-precision SciPy solve_ivp integration of the Lindblad master equation
    on the vectorized density matrix for the general (driven) case.

This is an independent implementation (no QuTiP, no pysuqu).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.integrate import solve_ivp


TOLERANCE = {
    "relative": 1e-6,
    "absolute": 1e-8,
    "rationale": "RK4 (200 steps/interval) vs DOP853 on the Lindblad equation.",
}


def lindblad_rhs(h, l_ops, rho):
    drho = -1j * (h @ rho - rho @ h)
    for l in l_ops:
        ldl = l.conj().T @ l
        drho += l @ rho @ l.conj().T - 0.5 * (ldl @ rho + rho @ ldl)
    return drho


def solve_lindblad(h, l_ops, times, rho0):
    d = h.shape[0]
    y0 = rho0.reshape(-1)

    def rhs(_t, y):
        rho = y.reshape(d, d)
        return lindblad_rhs(h, l_ops, rho).reshape(-1)

    sol = solve_ivp(rhs, (times[0], times[-1]), y0, t_eval=times, method="DOP853",
                    rtol=1e-12, atol=1e-14)
    assert sol.success, sol.message
    return [sol.y[:, i].reshape(d, d) for i in range(len(times))]


def encode(matrix_entries):
    return [[{"re": float(v.real), "im": float(v.imag)} for v in row] for row in matrix_entries]


def build_fixture():
    cases = []

    # Case 1: T1 relaxation. H=0, L = sigma_minus, start in |1>. rho11 = e^{-t},
    # rho00 = 1 - e^{-t}. Closed-form reference.
    times = [0.0, 0.1, 0.2, 0.5, 1.0, 2.0]
    sm = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    rho0 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    ref = []
    for t in times:
        rho = np.array([[1 - np.exp(-t), 0.0], [0.0, np.exp(-t)]], dtype=complex)
        ref.append(rho)
    cases.append({
        "name": "t1_relaxation",
        "hamiltonian": [[0.0, 0.0], [0.0, 0.0]],
        "drive_operators": [],
        "drive_samples": [],
        "time_points": times,
        "initial_state": [0.0, 1.0],
        "collapse_operators": [encode(sm)],
        "expected": [encode(r) for r in ref],
        "tolerance": TOLERANCE,
    })

    # Case 2: T2 dephasing. H=0, L = sigma_z, start in (|0>+|1>)/sqrt(2).
    # rho01 = 0.5 e^{-2t} (since L=sigma_z gives rate 2|L|^2 per coh element).
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho0_2 = np.outer(plus, plus.conj())
    times2 = [0.0, 0.25, 0.5, 1.0]
    ref2 = solve_lindblad(np.zeros((2, 2)), [sz], times2, rho0_2)
    cases.append({
        "name": "t2_dephasing",
        "hamiltonian": [[0.0, 0.0], [0.0, 0.0]],
        "drive_operators": [],
        "drive_samples": [],
        "time_points": times2,
        "initial_state": [complex(plus[0]).real, complex(plus[1]).real],
        "collapse_operators": [encode(sz)],
        "expected": [encode(r) for r in ref2],
        "tolerance": TOLERANCE,
    })

    # Case 3: driven qubit with both relaxation and dephasing (general case).
    f01 = 5.0 * 2 * np.pi
    h0 = np.array([[0.0, 0.0], [0.0, f01]], dtype=complex)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    times3 = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    drive = [0.3 * np.sin(2 * np.pi * 1.5 * t) for t in times3]
    sm3 = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    sz3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    # Solve time-dependent Lindblad with a piecewise-linear drive.
    d = 2
    rho0_3 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)

    def drive_at(t):
        i = min(max(int(np.floor(t / (times3[1] - times3[0]))), 0), len(times3) - 2)
        frac = (t - times3[i]) / (times3[i + 1] - times3[i])
        return drive[i] * (1 - frac) + drive[i + 1] * frac

    def rhs3(t, y):
        rho = y.reshape(d, d)
        h = h0 + drive_at(t) * sx
        return lindblad_rhs(h, [sm3, sz3], rho).reshape(-1)

    sol3 = solve_ivp(rhs3, (times3[0], times3[-1]), rho0_3.reshape(-1), t_eval=times3,
                     method="DOP853", rtol=1e-12, atol=1e-14)
    assert sol3.success
    ref3 = [sol3.y[:, i].reshape(d, d) for i in range(len(times3))]
    cases.append({
        "name": "driven_t1_t2",
        "hamiltonian": [[0.0, 0.0], [0.0, f01]],
        "drive_operators": [encode(sx)],
        "drive_samples": [drive],
        "time_points": times3,
        "initial_state": [1.0, 0.0],
        "collapse_operators": [encode(sm3), encode(sz3)],
        "expected": [encode(r) for r in ref3],
        "tolerance": TOLERANCE,
    })

    return {
        "schema": "suqu.p6-lindblad-fixtures.v1",
        "provenance": {
            "reference_class": "independent_numpy_scipy",
            "method": "Closed-form T1/T2 decay and independent SciPy solve_ivp Lindblad integration",
            "imports_pysuqu": False,
            "imports_qutip": False,
            "imports_qutip_test_stub": False,
            "uses_engine_output_as_reference": False,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "python_version": platform.python_version(),
        },
        "cases": cases,
    }


def normalized_json(fixture):
    return json.dumps(fixture, indent=2, allow_nan=False) + "\n"


def numerical_content(document):
    document = dict(document)
    provenance = dict(document["provenance"])
    for key in ("numpy_version", "scipy_version", "python_version"):
        provenance.pop(key, None)
    document["provenance"] = provenance
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "tests/fixtures/p6_lindblad.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        if numerical_content(checked_in) != numerical_content(json.loads(generated)):
            raise SystemExit(f"Fixture differs from generated numerical content: {args.output}")
        print(f"Lindblad fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent Lindblad fixtures: {args.output}")


if __name__ == "__main__":
    main()
