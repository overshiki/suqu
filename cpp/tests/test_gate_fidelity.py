#!/usr/bin/env python3
"""Gate-fidelity parity: engine gate_fidelity vs independent SciPy algorithm."""

import argparse
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def blobs(value):
    raw = np.asarray(value, dtype=complex)
    return b"".join(struct.pack("<dd", float(z.real), float(z.imag)) for z in raw.ravel())


def build_matrix_entries(matrix):
    def scalar(v):
        if isinstance(v, (int, float)):
            return float(v)
        return {"re": float(v["re"]), "im": float(v["im"])}
    return [[scalar(v) for v in row] for row in matrix]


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
        tol = case["tolerance"]
        operations = [
            {"op": "literal_matrix", "index": 0, "matrix": build_matrix_entries(case["hamiltonian"])},
            {"op": "literal_matrix", "index": 1, "matrix": build_matrix_entries(case["drive"])},
            {
                "op": "gate_fidelity",
                "index": 2,
                "static_hamiltonian_operand": 0,
                "drive_operand": 1,
                "drive_samples": [build_matrix_entries([[v]])[0][0] for v in case["drive_samples"]],
                "time_points": case["time_points"],
                "basis": case["basis"],
                "target_unitary": build_matrix_entries(case["target_unitary"]),
                "f01_ghz": case["f01_ghz"],
                "frame": case["frame"],
            },
            {"op": "store_result", "index": 3, "label": "gate", "operand": 2},
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8") as handle:
            json.dump({"version": 1, "operations": operations}, handle)
            handle.flush()
            result = subprocess.run([args.engine, handle.name], text=True, capture_output=True)
        assert result.returncode == 0, (case["name"], result.stderr)
        actual = json.loads(result.stdout)["gate"]
        expected = case["expected"]

        for key in ("process_fidelity", "average_gate_fidelity", "unitarity_error",
                    "average_leakage", "survival_probability", "leakage0", "leakage1"):
            a, e = float(actual[key]), float(expected[key])
            allowed = tol["absolute"] + tol["relative"] * max(abs(a), abs(e))
            assert abs(a - e) <= allowed, (case["name"], key, a, e, allowed)

        # Global-phase-insensitive comparison of the unitarized gate.
        def to_matrix(entries):
            return np.array([[complex(v["re"], v["im"]) if isinstance(v, dict) else complex(v) for v in row]
                             for row in entries], dtype=complex)
        U_actual, U_expected = to_matrix(actual["unitary"]), to_matrix(expected["unitary"])
        overlap = np.trace(U_expected.conj().T @ U_actual) / 2
        phase = np.exp(-1j * np.angle(overlap))
        assert np.max(np.abs(U_actual * phase - U_expected)) <= 1e-5, case["name"]
        print(f"PASS {case['name']}: pf={actual['process_fidelity']:.6f} agf={actual['average_gate_fidelity']:.6f} leakage={actual['average_leakage']:.2e}")


if __name__ == "__main__":
    main()
