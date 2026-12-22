#!/usr/bin/env python3
"""Export independent P105 QCIS synthesis fixtures.

Targets are generated with NumPy/SciPy (random SU(2)/SU(4), U3 angles,
named two-qubit gates).  Native logical pulse matrices are computed
independently with SciPy ``expm`` using the QCIS convention
``exp(-i * alpha/2 * (cos(phi) X + sin(phi) Y))`` (phase 0 is X,
pi/2 is Y).  This exporter does not
import pysuqu or QuTiP and never uses engine output as truth.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture_provenance import trusted_provenance  # noqa: E402
from scipy.linalg import expm

X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2.0)
I2 = np.eye(2, dtype=complex)
PI = math.pi


def save_complex(value: complex) -> dict:
    return {"re": float(np.real(value)), "im": float(np.imag(value))}


def save_matrix(matrix: np.ndarray) -> list:
    return [[save_complex(v) for v in row] for row in matrix]


def random_su2(rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(a)
    # Make QR unique with positive diagonal and normalize determinant to one.
    diag = np.diag(r)
    q = q * (np.conj(diag) / np.abs(diag))
    det = np.linalg.det(q)
    q = q * np.exp(-1j * np.angle(det) / 2.0)
    return q


def random_su4(rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(a)
    diag = np.diag(r)
    q = q * (np.conj(diag) / np.abs(diag))
    det = np.linalg.det(q)
    q = q * np.exp(-1j * np.angle(det) / 4.0)
    return q


def u3_matrix(theta: float, phi: float, lam: float) -> np.ndarray:
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return np.array(
        [
            [c, -np.exp(1j * lam) * s],
            [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c],
        ],
        dtype=complex,
    )


def native_pulse_matrix(gate: str, phase_rad: float) -> np.ndarray:
    alpha = PI if gate in ("X", "Y") else PI / 2.0
    axis = math.cos(phase_rad) * X + math.sin(phase_rad) * Y
    return expm(-1j * (alpha / 2.0) * axis)


def named_gate_matrices() -> dict:
    cz = np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)
    cnot = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex
    )
    iswap = np.array(
        [[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=complex
    )
    swap = np.array(
        [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex
    )
    b_gate = expm(1j * (PI / 4.0 * np.kron(X, X) + PI / 8.0 * np.kron(Y, Y)))
    return {
        "CZ": cz,
        "CNOT": cnot,
        "iSWAP": iswap,
        "SWAP": swap,
        "B": b_gate,
    }


def build_fixture() -> dict:
    rng = np.random.default_rng(1052025)
    single_matrices = [random_su2(rng) for _ in range(8)]
    u3_cases = []
    for _ in range(6):
        theta = float(rng.uniform(0.0, PI))
        phi = float(rng.uniform(-PI, PI))
        lam = float(rng.uniform(-PI, PI))
        u3_cases.append(
            {
                "theta": theta,
                "phi": phi,
                "lambda": lam,
                "matrix": save_matrix(u3_matrix(theta, phi, lam)),
            }
        )
    two_qubit = []
    for name, matrix in named_gate_matrices().items():
        two_qubit.append({"name": name, "matrix": save_matrix(matrix)})
    random_su4_cases = []
    for index in range(8):
        matrix = random_su4(rng)
        random_su4_cases.append(
            {"name": f"random_su4_{index}", "matrix": save_matrix(matrix)}
        )
    native_samples = []
    for gate in ("X", "Y", "X2P", "X2M", "Y2P", "Y2M"):
        for phase in (0.0, 0.3, PI / 2.0, -0.7, PI):
            native_samples.append(
                {
                    "gate": gate,
                    "phase_rad": float(phase),
                    "matrix": save_matrix(native_pulse_matrix(gate, phase)),
                }
            )
    return {
        "schema": "suqu.p105.qcis-synthesis.v1",
        "provenance": trusted_provenance(
            "independent NumPy/SciPy random unitaries and SciPy expm native ideal pulse matrices"
        ),
        "tolerance": {"absolute": 1e-9, "relative": 1e-9},
        "single_su2": [
            {"name": f"random_su2_{i}", "matrix": save_matrix(m)}
            for i, m in enumerate(single_matrices)
        ],
        "single_u3": u3_cases,
        "two_qubit_named": two_qubit,
        "two_qubit_random_su4": random_su4_cases,
        "native_pulse_samples": native_samples,
    }


def main() -> None:
    output = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "p105_qcis_synthesis.json"
    check = "--check" in sys.argv
    if "--output" in sys.argv:
        output = Path(sys.argv[sys.argv.index("--output") + 1])
    fixture = build_fixture()
    text = json.dumps(fixture, indent=2, sort_keys=True) + "\n"
    if check:
        if not output.exists() or output.read_text() != text:
            raise SystemExit(f"p105 QCIS synthesis fixture drift: {output}")
        print(f"p105 QCIS synthesis fixture check OK: {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
