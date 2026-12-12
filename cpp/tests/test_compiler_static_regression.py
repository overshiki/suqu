#!/usr/bin/env python3
"""End-to-end nontrivial static regression through compiler, engine, and glue."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def scalar(value):
    if isinstance(value, (int, float)):
        return float(value)
    return complex(float(value["re"]), float(value["im"]))


def assert_close(expected, actual, tolerance, label):
    assert math.isfinite(actual.real) and math.isfinite(actual.imag), label
    error = abs(expected - actual)
    allowed = tolerance["absolute"] + tolerance["relative"] * max(abs(expected), abs(actual))
    assert error <= allowed, (label, expected, actual, error, allowed)


def compare_results(expected, actual, tolerance):
    assert set(actual) == set(expected), (set(actual), set(expected))
    for label, expected_value in expected.items():
        if expected_value["kind"] == "spectrum":
            assert set(actual[label]) == {"eigenvalues", "eigenvectors"}, label
            expected_values = expected_value["eigenvalues"]
            actual_values = actual[label]["eigenvalues"]
            assert len(expected_values) == len(actual_values) == 2, label
            assert actual_values == sorted(actual_values), label
            for index, (expected_scalar, actual_scalar) in enumerate(
                zip(expected_values, actual_values)
            ):
                assert_close(expected_scalar, actual_scalar, tolerance, f"{label}[{index}]")
            vectors = actual[label]["eigenvectors"]
            assert len(vectors) == 2 and all(len(row) == 2 for row in vectors), label
        else:
            expected_matrix = expected_value["data"]
            actual_matrix = actual[label]
            assert len(expected_matrix) == len(actual_matrix), label
            for row_index, (expected_row, actual_row) in enumerate(
                zip(expected_matrix, actual_matrix)
            ):
                assert len(expected_row) == len(actual_row), (label, row_index)
                for column_index, (expected_scalar, actual_scalar) in enumerate(
                    zip(expected_row, actual_row)
                ):
                    assert_close(
                        scalar(expected_scalar), scalar(actual_scalar), tolerance,
                        f"{label}[{row_index}][{column_index}]",
                    )


def invoke_checked(arguments):
    result = subprocess.run(arguments, text=True, capture_output=True)
    assert result.returncode == 0, (arguments, result.stderr)
    assert result.stderr == "", (arguments, result.stderr)
    return result


def validate_ir(program, fixture):
    assert program["version"] == 1
    operations = program["operations"]
    assert len(operations) > 2, "regression must not be the old EC-only program"
    labels = []
    for index, operation in enumerate(operations):
        assert operation["index"] == index
        if operation["op"] == "build_operator":
            assert operation["nlevel"] == fixture["workspace_nlevel"]
        elif operation["op"] == "truncate":
            assert operation["old_nlevel"] == fixture["workspace_nlevel"]
            assert operation["new_nlevel"] == fixture["nlevel"]
        elif operation["op"] == "store_result":
            labels.append(operation["label"])
    assert set(labels) == set(fixture["expected"])
    assert len(labels) == len(set(labels))
    assert any(operation["op"] == "matmul" for operation in operations)
    assert any(operation["op"] == "kronecker_product" for operation in operations)
    assert any(operation["op"] == "add" for operation in operations)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("compiler")
    parser.add_argument("engine")
    parser.add_argument("glue")
    parser.add_argument("fixture")
    args = parser.parse_args()
    with open(args.fixture, encoding="utf-8") as handle:
        fixture = json.load(handle)
    assert not fixture["provenance"]["imports_pysuqu"]
    assert not fixture["provenance"]["imports_qutip"]
    assert not fixture["provenance"]["uses_engine_output_as_reference"]
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        circuit = directory / "mixed_circuit.json"
        program_path = directory / "static.ir.json"
        circuit.write_text(json.dumps(fixture["circuit"]), encoding="utf-8")
        compile_result = invoke_checked(
            [args.compiler, str(circuit), *fixture["compiler_options"], "-o", str(program_path)]
        )
        assert compile_result.stdout == ""
        program = json.loads(program_path.read_text(encoding="utf-8"))
        validate_ir(program, fixture)
        engine_result = invoke_checked([args.engine, str(program_path)])
        actual = json.loads(engine_result.stdout)
        compare_results(fixture["expected"], actual, fixture["tolerance"])

        # Repeat through the public pipeline, not only by invoking the two
        # stages manually. This verifies that complex static results survive
        # temporary IR handling and JSON serialization unchanged.
        glue_result = invoke_checked(
            [sys.executable, args.glue, str(circuit), "--compiler", args.compiler,
             "--engine", args.engine, "--compiler-arg=--static-demo",
             "--keep-ir", str(program_path)]
        )
        glue_actual = json.loads(glue_result.stdout)
        compare_results(fixture["expected"], glue_actual, fixture["tolerance"])
        assert json.loads(program_path.read_text(encoding="utf-8")) == program
    print("PASS nontrivial compiler -> engine -> complex static results regression")
    print("PASS public glue static regression with retained IR")


if __name__ == "__main__":
    main()
