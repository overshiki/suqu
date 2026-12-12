#!/usr/bin/env python3
"""Export independent closed-system time-evolution references.

Each case integrates d|psi>/dt = -i H(t) |psi> with SciPy solve_ivp (DOP853,
tight tolerances) — independent of QuTiP, pysuqu, and the Suqu engine. Drives
are piecewise-linear sample series evaluated at the output time points.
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
    "rationale": "Fixed-step RK4 vs high-precision DOP853; phase-aligned comparison.",
}


def evolve_reference(static_hamiltonian, drive_operators, drive_samples, time_points, initial_state,
                     observables=None):
    h0 = np.asarray(static_hamiltonian, dtype=complex)
    operators = [np.asarray(op, dtype=complex) for op in drive_operators]
    samples = [list(map(complex, row)) for row in drive_samples]
    times = np.asarray(time_points, dtype=float)
    y0 = np.asarray(initial_state, dtype=complex)

    def interp(row, t):
        n = len(row)
        if n == 1:
            return row[0]
        if t <= times[0]:
            return row[0]
        if t >= times[-1]:
            return row[-1]
        i = int(np.searchsorted(times, t) - 1)
        i = max(0, min(i, n - 2))
        t0, t1 = times[i], times[i + 1]
        frac = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        return row[i] * (1 - frac) + row[i + 1] * frac

    def rhs(t, y):
        h = h0.copy()
        for op, row in zip(operators, samples):
            c = interp(row, t)
            if c != 0:
                h = h + c * op
        return -1j * h @ y

    sol = solve_ivp(rhs, (times[0], times[-1]), y0, t_eval=times,
                    method="DOP853", rtol=1e-12, atol=1e-14)
    if not sol.success:
        raise RuntimeError(f"reference integration failed: {sol.message}")
    states = sol.y.T
    result = {
        "time_points": times.tolist(),
        "states": [[{"re": float(v.real), "im": float(v.imag)} for v in row] for row in states],
    }
    if observables:
        result["observables"] = []
        for obs in observables:
            o = np.asarray(obs, dtype=complex)
            values = [v.conj() @ o @ v for v in states]
            result["observables"].append(
                [{"re": float(v.real), "im": float(v.imag)} for v in values]
            )
    return result


def charge_operator(dimension):
    a = np.zeros((dimension, dimension), dtype=complex)
    for i in range(1, dimension):
        a[i - 1, i] = np.sqrt(i)
    return -0.5j * (a - a.conj().T)


def entries(matrix):
    return [[{"re": float(v.real), "im": float(v.imag)} for v in row] for row in matrix]


def build_fixture():
    cases = []

    # Case 1: driven 2-level transmon-like system, resonant-ish drive.
    h0_2lvl = [[0.0, 0.0], [0.0, 31.4]]
    drive_2lvl = charge_operator(2)
    drive_2lvl_entries = entries(drive_2lvl)
    t_11 = np.linspace(0, 10, 11).tolist()
    samples_2lvl = [[float(np.sin(2 * np.pi * i / 10.0)) for i in range(11)]]
    sigma_z = [[1.0, 0.0], [0.0, -1.0]]
    sigma_x = [[0.0, 1.0], [1.0, 0.0]]
    cases.append({
        "name": "driven_two_level_rabi",
        "static_hamiltonian": h0_2lvl,
        "drive_operators": [drive_2lvl_entries],
        "drive_samples": samples_2lvl,
        "time_points": t_11,
        "initial_state": [1.0, 0.0],
        "observables": [sigma_z, sigma_x],
        "expected": evolve_reference(h0_2lvl, [drive_2lvl], samples_2lvl, t_11, [1.0, 0.0],
                                     observables=[sigma_z, sigma_x]),
        "tolerance": TOLERANCE,
    })

    # Case 2: 3-level system with two drives and a nonzero static coupling.
    d = 3
    h0_3 = [[0.0, 0.3, 0.0], [0.3, 5.0, 0.4], [0.0, 0.4, 12.0]]
    op_a = np.zeros((d, d), dtype=complex)
    op_a[0, 1] = 0.5j
    op_a[1, 0] = -0.5j
    op_b = np.zeros((d, d), dtype=complex)
    op_b[1, 2] = 0.25
    op_b[2, 1] = 0.25
    t_6 = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    sa = [[0.0, 1.0, 0.0, -1.0, 0.0, 0.5]]
    sb = [[1.0, 1.0, -1.0, -1.0, 1.0, 1.0]]
    cases.append({
        "name": "three_level_two_drives",
        "static_hamiltonian": h0_3,
        "drive_operators": [entries(op_a), entries(op_b)],
        "drive_samples": sa + sb,
        "time_points": t_6,
        "initial_state": [1.0, 0.0, 0.0],
        "expected": evolve_reference(h0_3, [op_a, op_b], sa + sb, t_6, [1.0, 0.0, 0.0]),
        "tolerance": TOLERANCE,
    })

    return {
        "schema": "suqu.p5-dynamics-fixtures.v1",
        "provenance": {
            "reference_class": "independent_numpy_scipy",
            "method": "Independent SciPy solve_ivp (DOP853, rtol=1e-12) closed-system Schrödinger evolution",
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
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "tests/fixtures/p5_dynamics.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        if numerical_content(checked_in) != numerical_content(json.loads(generated)):
            raise SystemExit(f"Fixture differs from generated numerical content: {args.output}")
        print(f"Dynamics fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent dynamics fixtures: {args.output}")


if __name__ == "__main__":
    main()
