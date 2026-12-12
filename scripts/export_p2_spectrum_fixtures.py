#!/usr/bin/env python3
"""Export independent complex Hermitian eigensolver fixtures for Suqu.

NumPy/SciPy linear algebra is used directly; neither pysuqu, QuTiP, nor their
test stubs are imported.  Golden eigenvalues and eigenvectors come from SciPy,
and each case also stores the input matrix and comparison tolerances.

    python3 scripts/export_p2_spectrum_fixtures.py
    python3 scripts/export_p2_spectrum_fixtures.py --check

The checked-in JSON is consumed by the C++ test executable; Python is not
needed during normal builds or tests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

try:
    import numpy as np
    import scipy
    import scipy.linalg
except ImportError as exc:
    raise SystemExit(
        "P2 fixture generation requires NumPy and SciPy. "
        "The checked-in JSON can be tested without either package."
    ) from exc


TOLERANCE = {
    "relative": 5e-12,
    "absolute": 1e-12,
    "rationale": (
        "Double-precision dense eigensolver comparison; covers cross-library "
        "rounding without accepting eigenvalue or Hermiticity errors."
    ),
    "hermitian_relative": 1e-13,
}


def scalar(value):
    value = complex(value)
    if value.imag == 0.0:
        return value.real
    return {"re": value.real, "im": value.imag}


def matrix(values):
    array = np.asarray(values, dtype=complex)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("Expected a finite matrix")
    return [[scalar(value) for value in row] for row in array]


def spectrum_case(name, values):
    values = np.asarray(values, dtype=complex)
    if values.shape[0] != values.shape[1]:
        raise ValueError("Spectrum input must be square")
    eigenvalues, eigenvectors = scipy.linalg.eigh(values)
    return {
        "name": name,
        "matrix": matrix(values),
        "eigenvalues": eigenvalues.tolist(),
        "eigenvectors": matrix(eigenvectors),
        "tolerance": TOLERANCE,
    }


def build_fixture():
    real_4x4 = np.array(
        [
            [4.0, 1.0, 2.0, -1.0],
            [1.0, -3.0, 0.5, 0.25],
            [2.0, 0.5, 0.0, 1.5],
            [-1.0, 0.25, 1.5, 2.0],
        ]
    )
    complex_3x3 = np.array(
        [
            [1.0, 2.0 - 1.5j, -0.5j],
            [2.0 + 1.5j, -2.0, 1.0 + 0.25j],
            [0.5j, 1.0 - 0.25j, 3.0],
        ]
    )
    # Construct a non-diagonal matrix with exact degeneracy 1.0. This tests
    # that the implementation preserves a complete orthonormal eigenspace.
    unitary = scipy.linalg.qr(
        np.array(
            [
                [1.0 + 1j, 2.0 - 1j, 0.5 + 0.5j],
                [-1.0 + 0.5j, 1.0 + 1j, 2.0 - 1j],
                [0.5 - 0.5j, -1.0 + 1j, 1.0],
            ]
        )
    )[0]
    degenerate = unitary @ np.diag([1.0, 1.0, -2.0]) @ unitary.conj().T
    # A scale test prevents a fixed absolute tolerance from accepting a
    # visibly non-Hermitian matrix merely because all entries are large.
    large_scale = complex_3x3 * 1e100
    return {
        "schema": "suqu.p2-spectrum-fixtures.v1",
        "provenance": {
            "imports_qutip_test_stub": False,
            "uses_engine_output_as_reference": False,
            "reference_class": "independent_numpy_scipy",
            "method": "Independent scipy.linalg.eigh on explicitly constructed Hermitian matrices",
            "imports_pysuqu": False,
            "imports_qutip": False,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "python_version": platform.python_version(),
        },
        "tolerance": TOLERANCE,
        "cases": [
            spectrum_case("nontrivial_real_symmetric_4x4", real_4x4),
            spectrum_case("complex_hermitian_3x3", complex_3x3),
            spectrum_case("complex_degenerate_eigenvalue", degenerate),
            spectrum_case("complex_hermitian_large_scale_1e100", large_scale),
        ],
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
    default_path = Path(__file__).resolve().parents[1] / "tests/fixtures/p2_spectrum.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=default_path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        try:
            checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"Cannot read valid fixture {args.output}: {exc}") from exc
        if numerical_content(checked_in) != numerical_content(json.loads(generated)):
            raise SystemExit(
                f"Fixture differs from generated numerical content: {args.output}\n"
                "Run scripts/export_p2_spectrum_fixtures.py and inspect the diff."
            )
        print(f"Spectrum fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent complex spectrum fixtures: {args.output}")


if __name__ == "__main__":
    main()
