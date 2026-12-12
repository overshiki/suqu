#!/usr/bin/env python3
"""Grounded/floating transmon spectrum parity through compiler and engine."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def scalar(value):
    return complex(value) if isinstance(value, (int, float)) else complex(value["re"], value["im"])


def matrix(values):
    return np.array([[scalar(value) for value in row] for row in values], dtype=complex)


def close(expected, actual, tolerance, label):
    assert math.isfinite(actual), (label, actual)
    error = abs(expected - actual)
    allowed = tolerance["absolute"] + tolerance["relative"] * max(abs(expected), abs(actual))
    assert error <= allowed, (label, expected, actual, error, allowed)


def test_case(compiler, engine, case):
    with tempfile.TemporaryDirectory() as temporary:
        spec = Path(temporary) / "transmon.json"
        ir = Path(temporary) / "spectrum.ir.json"
        spec.write_text(json.dumps(case["spec"]), encoding="utf-8")
        compile_result = subprocess.run(
            [compiler, str(spec), "--hamiltonian", "--spectrum", "-o", str(ir)],
            text=True, capture_output=True,
        )
        assert compile_result.returncode == 0, compile_result.stderr
        result = subprocess.run([engine, str(ir)], text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        results = json.loads(result.stdout)
        analysis = results["analysis"]
        tolerance = case["tolerance"]
        for label in ("absolute_eigenvalues", "relative_eigenvalues"):
            expected = case[label]
            actual = analysis[label]
            assert len(expected) == len(actual) == case["nlevel"][0]
            assert actual == sorted(actual), (case["name"], label)
            for index, (expected_value, actual_value) in enumerate(zip(expected, actual)):
                close(expected_value, actual_value, tolerance, f"{case['name']}/{label}[{index}]")
        close(case["f01_GHz"], analysis["f01_GHz"], tolerance, case["name"] + "/f01")
        close(case["anharmonicity_GHz"], analysis["anharmonicity_GHz"], tolerance,
              case["name"] + "/anharmonicity")
        hamiltonian = matrix(case["hamiltonian"])
        eigenvectors = matrix(analysis["eigenvectors"])
        reference_vectors = matrix(case["eigenvectors"])
        np.testing.assert_allclose(
            eigenvectors.conj().T @ eigenvectors,
            np.eye(len(eigenvectors)),
            rtol=tolerance["relative"], atol=tolerance["absolute"],
        )
        for index, eigenvalue in enumerate(analysis["absolute_eigenvalues"]):
            residual = hamiltonian @ eigenvectors[:, index] - eigenvalue * eigenvectors[:, index]
            assert np.max(np.abs(residual)) <= tolerance["absolute"] + tolerance["relative"] * max(1, abs(eigenvalue))
        # The fixtures use nondegenerate spectra, so phase alignment gives a
        # direct selected-eigenstate comparison without relying on signs.
        selected = case["selected_eigenstate_index"]
        actual_state = eigenvectors[:, selected]
        reference_state = reference_vectors[:, selected]
        overlap = np.vdot(reference_state, actual_state)
        assert abs(overlap) > 0.99
        actual_aligned = actual_state * np.exp(1j * np.angle(overlap))
        np.testing.assert_allclose(
            actual_aligned, reference_state,
            rtol=tolerance["relative"], atol=tolerance["absolute"],
        )
        # Compare every nondegenerate eigenstate after phase alignment as well.
        for index in range(len(eigenvectors)):
            overlap = np.vdot(reference_vectors[:, index], eigenvectors[:, index])
            assert abs(overlap) > 0.99, (case["name"], index, overlap)
            aligned = eigenvectors[:, index] * np.exp(1j * np.angle(overlap))
            np.testing.assert_allclose(
                aligned, reference_vectors[:, index],
                rtol=tolerance["relative"], atol=tolerance["absolute"],
            )
    print(f"PASS {case['name']}: levels, f01, anharmonicity, residuals, and eigenstates")


def test_rejections(compiler, fixture):
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "spec.json"
        spec = fixture["cases"][0]["spec"]
        path.write_text(json.dumps(spec), encoding="utf-8")
        missing_mode = subprocess.run(
            [compiler, str(path), "--spectrum"], text=True, capture_output=True
        )
        assert missing_mode.returncode == 1
        assert "--spectrum requires --hamiltonian" in missing_mode.stderr
        spec = dict(spec)
        spec["structure_index"] = [1, 1]
        path.write_text(json.dumps(spec), encoding="utf-8")
        multi = subprocess.run(
            [compiler, str(path), "--hamiltonian", "--spectrum"], text=True, capture_output=True
        )
        assert multi.returncode == 1
        assert "exactly one circuit mode" in multi.stderr
        spec = fixture["cases"][0]["spec"]
        spec["trunc_ener_level"] = [2]
        path.write_text(json.dumps(spec), encoding="utf-8")
        low = subprocess.run(
            [compiler, str(path), "--hamiltonian", "--spectrum"], text=True, capture_output=True
        )
        assert low.returncode == 1
        assert "at least 3" in low.stderr
    print("PASS transmon spectrum mode validation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("compiler")
    parser.add_argument("engine")
    parser.add_argument("fixture")
    args = parser.parse_args()
    with open(args.fixture, encoding="utf-8") as handle:
        fixture = json.load(handle)
    assert not fixture["provenance"]["imports_pysuqu"]
    assert not fixture["provenance"]["imports_qutip"]
    assert not fixture["provenance"]["uses_engine_output_as_reference"]
    for case in fixture["cases"]:
        test_case(args.compiler, args.engine, case)
    test_rejections(args.compiler, fixture)


if __name__ == "__main__":
    main()
