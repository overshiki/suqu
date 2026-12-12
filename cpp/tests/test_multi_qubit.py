#!/usr/bin/env python3
"""Three-mode F-G-F coupler Hamiltonian parity with independent NumPy references."""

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
    return np.array([[scalar(v) for v in row] for row in values], dtype=complex)


def close(expected, actual, tolerance, label):
    assert math.isfinite(actual), (label, actual)
    error = abs(expected - actual)
    allowed = tolerance["absolute"] + tolerance["relative"] * max(abs(expected), abs(actual))
    assert error <= allowed, (label, expected, actual, error, allowed)


def compare_matrix(expected, actual, tolerance, label):
    e, a = matrix(expected), matrix(actual)
    assert e.shape == a.shape, (label, e.shape, a.shape)
    np.testing.assert_allclose(a, e, rtol=tolerance["relative"], atol=tolerance["absolute"], err_msg=label)


def run(compiler, engine, spec_path, ir_path, *extra):
    result = subprocess.run(
        [compiler, str(spec_path), "--hamiltonian", "-o", str(ir_path), *extra],
        text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    result = subprocess.run([engine, str(ir_path)], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("compiler")
    parser.add_argument("engine")
    parser.add_argument("fixture")
    args = parser.parse_args()
    with open(args.fixture, encoding="utf-8") as handle:
        fixture = json.load(handle)
    p = fixture["provenance"]
    assert not p["imports_pysuqu"] and not p["imports_qutip"]
    assert not p["uses_cache"] and not p["uses_engine_output_as_reference"]
    case = fixture["cases"][0]
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        spec = directory / "fgf.json"
        ir = directory / "fgf.ir.json"
        spec.write_text(json.dumps(case["spec"]), encoding="utf-8")
        actual = run(args.compiler, args.engine, spec, ir)

        assert actual["hamiltonian_2pi_GHz"]
        n = case["nlevel"]
        dim = int(np.prod(n))
        assert len(actual["hamiltonian_2pi_GHz"]) == dim, (
            "subsystem ordering / truncation produced wrong dimension", len(actual["hamiltonian_2pi_GHz"]), dim)
        compare_matrix(case["hamiltonian"], actual["hamiltonian_2pi_GHz"], case["tolerance"], "hamiltonian")
        expected_eigs = np.array(case["eigenvalues"])
        actual_eigs = np.linalg.eigvalsh(matrix(actual["hamiltonian_2pi_GHz"]).real)
        np.testing.assert_allclose(actual_eigs, expected_eigs,
                                   rtol=case["tolerance"]["relative"],
                                   atol=case["tolerance"]["absolute"])
    print(f"PASS {case['name']}: complete 3-mode Hamiltonian, subsystem ordering, truncation, eigenvalues")

    # Coupling metrics through the compiler's --coupling mode.
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        spec = directory / "fgf.json"
        ir = directory / "fgf-coupling.ir.json"
        spec.write_text(json.dumps(case["spec"]), encoding="utf-8")
        actual = run(args.compiler, args.engine, spec, ir, "--coupling")
        assert "coupling_metrics" in actual, actual.keys()
        metrics = actual["coupling_metrics"]
        expected = case["expected_metrics"]
        assert metrics["state_index"] == expected["state_index"], (metrics["state_index"], expected["state_index"])
        for key, expected_value in expected.items():
            if key == "state_index":
                continue
            actual_value = metrics["values"][key]
            close(expected_value, actual_value, case["tolerance"], f"metrics/{key}")
    print(f"PASS {case['name']}: coupling metrics (mode f01s, qc_g, qq_g, qq_geff)")


if __name__ == "__main__":
    main()
