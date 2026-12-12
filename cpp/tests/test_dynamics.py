#!/usr/bin/env python3
"""Closed-system time-evolution parity against independent SciPy references."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def c(value):
    if isinstance(value, (int, float)):
        return complex(value)
    if isinstance(value, dict):
        return complex(value["re"], value["im"])
    return complex(value[0], value[1])


def to_complex_matrix(entries):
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
        tolerance = case["tolerance"]
        observables = case.get("observables", [])
        operations = [
            {
                "op": "evolve",
                "index": 0,
                "static_hamiltonian": case["static_hamiltonian"],
                "drive_operators": case["drive_operators"],
                "drive_samples": case["drive_samples"],
                "time_points": case["time_points"],
                "initial_state": case["initial_state"],
            },
            {"op": "store_result", "index": 1, "label": "evolution", "operand": 0},
        ]
        # One literal_matrix + expectation per observable.
        for obs_index, observable in enumerate(observables):
            literal_index = 2 + 3 * obs_index
            expectation_index = literal_index + 1
            store_index = literal_index + 2
            operations.append(
                {"op": "literal_matrix", "index": literal_index,
                 "matrix": [[{"re": float(v), "im": 0.0} for v in row] for row in observable]}
            )
            operations.append(
                {"op": "expectation", "index": expectation_index, "state": 0, "operator": literal_index}
            )
            operations.append(
                {"op": "store_result", "index": store_index,
                 "label": f"observable_{obs_index}", "operand": expectation_index}
            )
        program = {"version": 1, "operations": operations}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8") as handle:
            json.dump(program, handle)
            handle.flush()
            result = subprocess.run([args.engine, handle.name], text=True, capture_output=True)
        assert result.returncode == 0, (case["name"], result.stderr)
        results = json.loads(result.stdout)
        actual = results["evolution"]
        expected = case["expected"]
        assert actual["time_points"] == expected["time_points"], case["name"]

        max_error = 0.0
        for k, (actual_state, expected_state) in enumerate(zip(actual["states"], expected["states"])):
            a = np.array([c(v) for v in actual_state], dtype=complex)
            e = np.array([c(v) for v in expected_state], dtype=complex)
            assert abs(np.linalg.norm(a) - 1.0) < 1e-6, (case["name"], k, np.linalg.norm(a))
            overlap = np.vdot(e, a)
            phase = np.exp(-1j * np.angle(overlap))
            error = float(np.max(np.abs(a * phase - e)))
            allowed = tolerance["absolute"] + tolerance["relative"]
            assert error <= allowed, (case["name"], k, error, allowed)
            max_error = max(max_error, error)
        print(f"PASS {case['name']}: {len(actual['states'])} time points, phase-aligned max error {max_error:.3e}")

        for obs_index in range(len(observables)):
            actual_obs = np.array([c(v) for v in results[f"observable_{obs_index}"]], dtype=complex)
            expected_obs = np.array([c(v) for v in expected["observables"][obs_index]], dtype=complex)
            obs_error = float(np.max(np.abs(actual_obs - expected_obs)))
            allowed = tolerance["absolute"] + tolerance["relative"]
            assert obs_error <= allowed, (case["name"], f"observable_{obs_index}", obs_error, allowed)
            print(f"PASS {case['name']} observable_{obs_index}: max error {obs_error:.3e}")


if __name__ == "__main__":
    main()
