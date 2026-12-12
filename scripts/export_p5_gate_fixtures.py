#!/usr/bin/env python3
"""Export independent gate-fidelity references.

Each case evolves the two computational basis kets under a sampled drive with
SciPy solve_ivp (DOP853), projects onto the {|0>,|1>} subspace, optionally
corrects the rotating frame, and computes process/average-gate fidelity,
unitarity error, and leakage with the same formulas as the engine. This is an
independent implementation of the fidelity algorithm (no QuTiP, no pysuqu).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.integrate import solve_ivp


TOLERANCE = {
    "relative": 1e-4,
    "absolute": 1e-7,
    "rationale": "RK4 (200 steps/interval) vs DOP853 state evolution over ~20 ns; fidelity/leakage agree to ~1e-7.",
}


def charge_operator(dimension):
    a = np.zeros((dimension, dimension), dtype=complex)
    for i in range(1, dimension):
        a[i - 1, i] = math.sqrt(i)
    return -0.5j * (a - a.conj().T)


def simulate(hamiltonian, drive, samples, times, basis, target, f01, frame):
    h = np.asarray(hamiltonian, dtype=complex)
    d = np.asarray(drive, dtype=complex)
    t = np.asarray(times, dtype=float)
    s = [complex(v) for v in samples]
    n = len(t)

    def interp(tt):
        if tt <= t[0]:
            return s[0]
        if tt >= t[-1]:
            return s[-1]
        i = int(np.searchsorted(t, tt) - 1)
        i = max(0, min(i, n - 2))
        frac = (tt - t[i]) / (t[i + 1] - t[i]) if t[i + 1] > t[i] else 0.0
        return s[i] * (1 - frac) + s[i + 1] * frac

    def rhs(tt, y):
        return -1j * (h + interp(tt) * d) @ y

    basis = [np.asarray(b, dtype=complex) for b in basis]
    evolved = [
        solve_ivp(rhs, (t[0], t[-1]), b, t_eval=[t[-1]], method="DOP853",
                  rtol=1e-12, atol=1e-14).y.T[0]
        for b in basis
    ]
    raw = np.array([[basis[row].conj() @ evolved[col] for col in range(2)] for row in range(2)])
    duration = t[-1] - t[0]
    if frame == "rotating":
        phase = np.exp(1j * 2 * np.pi * f01 * duration)
        raw = raw.copy()
        raw[0, 0] *= phase
        raw[1, 1] *= phase
    target = np.asarray(target, dtype=complex)
    process_fidelity = abs(np.trace(target.conj().T @ raw)) ** 2 / 4
    u, _, vh = np.linalg.svd(raw)
    unitary = u @ vh
    unitary = unitary / np.sqrt(np.linalg.det(unitary))
    unitarity_error = abs(np.trace(unitary.conj().T @ target) / 2) ** 2
    average_gate_fidelity = (unitarity_error + process_fidelity) / 2
    projected = [
        abs(basis[0].conj() @ ev) ** 2 + abs(basis[1].conj() @ ev) ** 2 for ev in evolved
    ]
    survivals = [float(p) for p in projected]
    average_leakage = float(np.mean([1 - p for p in projected]))
    return {
        "raw_unitary": [[{"re": float(v.real), "im": float(v.imag)} for v in row] for row in raw],
        "unitary": [[{"re": float(v.real), "im": float(v.imag)} for v in row] for row in unitary],
        "process_fidelity": float(process_fidelity),
        "average_gate_fidelity": float(average_gate_fidelity),
        "unitarity_error": float(unitarity_error),
        "average_leakage": average_leakage,
        "survival_probability": float(np.mean(survivals)),
        "leakage0": float(1 - survivals[0]),
        "leakage1": float(1 - survivals[1]),
    }


def build_fixture():
    cases = []

    # Case 1: ideal 2-level X gate. H0=0, constant drive amplitude pi/2 over 1 ns
    # gives Rx(pi) = -i*X exactly (fidelity 1).
    n = 101
    times = np.linspace(0, 1, n).tolist()
    amp = math.pi / 2
    samples = [amp] * n
    cases.append({
        "name": "ideal_two_level_x_gate",
        "hamiltonian": [[0.0, 0.0], [0.0, 0.0]],
        "drive": [[0.0, 1.0], [1.0, 0.0]],
        "drive_samples": samples,
        "time_points": times,
        "basis": [[1.0, 0.0], [0.0, 1.0]],
        "target_unitary": [[0.0, 1.0], [1.0, 0.0]],
        "f01_ghz": 0.0,
        "frame": "lab",
        "expected": simulate([[0.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [1.0, 0.0]],
                             samples, times, [[1.0, 0.0], [0.0, 1.0]],
                             [[0.0, 1.0], [1.0, 0.0]], 0.0, "lab"),
        "tolerance": TOLERANCE,
    })

    # Case 2: grounded-transmon drive with leakage (real 3-level system).
    hamiltonian = [
        [-0.3683301411234868, 0.0, -1.0252415982282135],
        [0.0, 29.538264492077186, 0.0],
        [-1.0252415982282135, 0.0, 58.06398482108363],
    ]
    f01 = 29.538264492077186 / (2 * math.pi)
    duration = 20.0
    dt = 0.1
    count = int(round(duration / dt)) + 1
    t = np.arange(count) * dt
    envelope = 0.5 * (1 - np.cos(2 * np.pi * t / duration))
    drive_samples = list(0.25 * envelope * np.cos(2 * np.pi * f01 * t))
    drive = charge_operator(3)
    cases.append({
        "name": "grounded_transmon_driven_x",
        "hamiltonian": hamiltonian,
        "drive": [[{"re": float(v.real), "im": float(v.imag)} for v in row] for row in drive],
        "drive_samples": [{"re": float(v), "im": 0.0} for v in drive_samples],
        "time_points": [float(x) for x in t],
        "basis": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "target_unitary": [[0.0, 1.0], [1.0, 0.0]],
        "f01_ghz": f01,
        "frame": "rotating",
        "expected": simulate(hamiltonian, drive, drive_samples, t,
                             [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                             [[0.0, 1.0], [1.0, 0.0]], f01, "rotating"),
        "tolerance": TOLERANCE,
    })

    return {
        "schema": "suqu.p5-gate-fixtures.v1",
        "provenance": {
            "reference_class": "independent_numpy_scipy",
            "method": "Independent SciPy solve_ivp gate-fidelity algorithm (projection, frame, SU(2) unitarization, leakage)",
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
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "tests/fixtures/p5_gate.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        if numerical_content(checked_in) != numerical_content(json.loads(generated)):
            raise SystemExit(f"Fixture differs from generated numerical content: {args.output}")
        print(f"Gate fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent gate-fidelity fixtures: {args.output}")


if __name__ == "__main__":
    main()
