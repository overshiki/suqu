#!/usr/bin/env python3
"""Lindblad/open-system evolution parity against independent references."""

import argparse
import json
import subprocess
import tempfile

import numpy as np


def c(value):
    if isinstance(value, (int, float)):
        return complex(value)
    if isinstance(value, dict):
        return complex(value["re"], value["im"])
    return complex(value[0], value[1])


def matrix(entries):
    return np.array([[c(v) for v in row] for row in entries], dtype=complex)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine")
    parser.add_argument("fixture")
    args = parser.parse_args()
    with open(args.fixture, encoding="utf-8") as handle:
        fixture = json.load(handle)
    p = fixture["provenance"]
    assert not p["imports_pysuqu"] and not p["imports_qutip"]
    assert not p["uses_engine_output_as_reference"]

    for case in fixture["cases"]:
        operations = [
            {
                "op": "evolve",
                "index": 0,
                "static_hamiltonian": case["hamiltonian"],
                "drive_operators": case["drive_operators"],
                "drive_samples": case["drive_samples"],
                "time_points": case["time_points"],
                "initial_state": case["initial_state"],
                "collapse_operators": case["collapse_operators"],
                "collapse_operands": [],
            },
            {"op": "store_result", "index": 1, "label": "rho", "operand": 0},
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8") as handle:
            json.dump({"version": 1, "operations": operations}, handle)
            handle.flush()
            result = subprocess.run([args.engine, handle.name], text=True, capture_output=True)
        assert result.returncode == 0, (case["name"], result.stderr)
        out = json.loads(result.stdout)["rho"]
        assert out["kind"] == "density_evolution", case["name"]
        tol = case["tolerance"]
        max_error = 0.0
        for rho_actual_entries, rho_expected_entries in zip(out["densities"], case["expected"]):
            actual = matrix(rho_actual_entries)
            expected = matrix(rho_expected_entries)
            # Density matrices: Hermitian, unit trace.
            assert np.max(np.abs(actual - actual.conj().T)) < 1e-8, (case["name"], "hermiticity")
            assert abs(np.trace(actual).real - 1.0) < 1e-8, (case["name"], "trace", np.trace(actual))
            error = np.max(np.abs(actual - expected))
            allowed = tol["absolute"] + tol["relative"] * max(1.0, np.max(np.abs(expected)))
            assert error <= allowed, (case["name"], error, allowed)
            max_error = max(max_error, error)
        print(f"PASS {case['name']}: {len(out['densities'])} density matrices, max error {max_error:.3e}")


if __name__ == "__main__":
    main()
