#!/usr/bin/env python3
"""Compare complete Eigen-basis Hamiltonian matrices with NumPy references."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile


def scalar(value):
    return complex(value) if isinstance(value, (int, float)) else complex(value["re"], value["im"])


def compare_matrix(expected, actual, tolerance, label):
    assert len(expected) == len(actual), (label, len(expected), len(actual))
    for row, (expected_row, actual_row) in enumerate(zip(expected, actual)):
        assert len(expected_row) == len(actual_row), (label, row)
        for column, (expected_value, actual_value) in enumerate(zip(expected_row, actual_row)):
            expected_value, actual_value = scalar(expected_value), scalar(actual_value)
            assert math.isfinite(actual_value.real) and math.isfinite(actual_value.imag), label
            error = abs(expected_value - actual_value)
            allowed = tolerance["absolute"] + tolerance["relative"] * max(
                abs(expected_value), abs(actual_value)
            )
            assert error <= allowed, (label, row, column, expected_value, actual_value, error)


def execute(engine, ir_path):
    result = subprocess.run([engine, str(ir_path)], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def circuit_case(compiler, engine, case):
    with tempfile.TemporaryDirectory() as temporary:
        spec = Path(temporary) / "circuit.json"
        ir = Path(temporary) / "hamiltonian.ir.json"
        spec.write_text(json.dumps(case["spec"]), encoding="utf-8")
        arguments = [compiler, str(spec), "--hamiltonian", "-o", str(ir)]
        if any(case["charges"]):
            arguments += ["--charge-offsets", ",".join(map(str, case["charges"]))]
        result = subprocess.run(arguments, text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        actual = execute(engine, ir)
        assert set(actual) == set(case["expected"]), (set(actual), set(case["expected"]))
        for label, expected in case["expected"].items():
            compare_matrix(expected, actual[label], case["tolerance"], case["name"] + "/" + label)
    print(f"PASS {case['name']} complete Hamiltonian and term matrices")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("compiler")
    parser.add_argument("engine")
    parser.add_argument("fixture")
    parser.add_argument("--direct-ir", required=True)
    args = parser.parse_args()
    with open(args.fixture, encoding="utf-8") as handle:
        fixture = json.load(handle)
    assert not fixture["provenance"]["imports_pysuqu"]
    assert not fixture["provenance"]["imports_qutip"]
    assert not fixture["provenance"]["uses_engine_output_as_reference"]
    for case in fixture["cases"]:
        circuit_case(args.compiler, args.engine, case)
    direct = fixture["direct_model_case"]
    actual = execute(args.engine, args.direct_ir)
    assert set(actual) == set(direct["expected"])
    assert "hamil_j_2pi_GHz" in actual
    for label, expected in direct["expected"].items():
        compare_matrix(expected, actual[label], direct["tolerance"], direct["name"] + "/" + label)
    print("PASS direct two-mode Josephson pair, charge offsets, and all term matrices")


if __name__ == "__main__":
    main()
