#!/usr/bin/env python3
"""Integration test for suquc -> suqu_engine and the engine's CLI failures."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile


def run_checked(arguments, **kwargs):
    result = subprocess.run(arguments, text=True, capture_output=True, **kwargs)
    if result.returncode != 0:
        raise AssertionError(f"Command failed: {arguments}\n{result.stderr}")
    return result


def close(expected, actual, tolerance, label):
    if not math.isfinite(actual):
        raise AssertionError(f"{label}: non-finite result {actual}")
    error = abs(expected - actual)
    allowed = tolerance["absolute"] + tolerance["relative"] * max(abs(expected), abs(actual))
    if error > allowed:
        raise AssertionError(f"{label}: {expected} != {actual}; error {error} > {allowed}")


def compiler_integration(compiler, engine, fixture_path):
    with open(fixture_path, encoding="utf-8") as handle:
        fixture = json.load(handle)["compiler_integration"]
    with tempfile.TemporaryDirectory() as directory:
        circuit_path = Path(directory) / "circuit.json"
        ir_path = Path(directory) / "program.ir.json"
        circuit_path.write_text(json.dumps(fixture["circuit"]), encoding="utf-8")
        compile_result = run_checked(
            [compiler, str(circuit_path), "--output", str(ir_path)]
        )
        assert compile_result.stdout == "", "file compilation should not write IR to stdout"
        program = json.loads(ir_path.read_text(encoding="utf-8"))
        assert program["version"] == 1
        assert len(program["operations"]) == 2
        diagonalize = program["operations"][0]
        assert diagonalize["op"] == "diagonalize"
        expected_ec = fixture["expected_ec"]
        assert len(diagonalize["matrix"]) == len(expected_ec) == 2
        for row, expected_row in zip(diagonalize["matrix"], expected_ec):
            for actual, expected in zip(row, expected_row):
                close(expected, actual, fixture["tolerance"], "compiled_ec")
        engine_result = run_checked([engine, str(ir_path)])
        result = json.loads(engine_result.stdout)
        spectrum = result[fixture["result_label"]]
        assert len(spectrum["eigenvalues"]) == 2
        for expected, actual in zip(fixture["expected_eigenvalues"], spectrum["eigenvalues"]):
            close(expected, actual, fixture["tolerance"], "compiled_ec_eigenvalue")
        assert len(spectrum["eigenvectors"]) == 2
        assert all(len(row) == 2 for row in spectrum["eigenvectors"])
    print("PASS nontrivial suquc -> suqu_engine two-mode EC spectrum")


def expect_failure(engine, program, expected_error, directory, name):
    path = Path(directory) / f"{name}.json"
    path.write_text(json.dumps(program) if not isinstance(program, str) else program,
                    encoding="utf-8")
    result = subprocess.run([engine, str(path)], text=True, capture_output=True)
    assert result.returncode == 1, (name, result.returncode, result.stderr)
    assert expected_error in result.stderr, (name, result.stderr)
    assert result.stdout == "", (name, result.stdout)


def cli_failures(engine):
    base = {"version": 1, "operations": []}
    with tempfile.TemporaryDirectory() as directory:
        no_arguments = subprocess.run([engine], text=True, capture_output=True)
        assert no_arguments.returncode == 2
        assert "Usage:" in no_arguments.stderr
        extra_arguments = subprocess.run([engine, "a", "b"], text=True, capture_output=True)
        assert extra_arguments.returncode == 2
        missing = subprocess.run(
            [engine, str(Path(directory) / "missing.json")], text=True, capture_output=True
        )
        assert missing.returncode == 1 and "cannot open" in missing.stderr
        expect_failure(engine, "{", "unexpected end", directory, "malformed")
        expect_failure(
            engine,
            {"version": 2, "operations": []},
            "unsupported IR version",
            directory,
            "version",
        )
        expect_failure(
            engine,
            {"version": 1, "operations": [{"op": "not_a_real_operation", "index": 0}]},
            "unsupported operation",
            directory,
            "unsupported",
        )
        expect_failure(
            engine,
            {
                "version": 1,
                "operations": [
                    {"op": "diagonalize", "index": 0, "matrix": [[1, 2], [3, 4]]}
                ],
            },
            "Hermitian",
            directory,
            "non_hermitian",
        )
        expect_failure(
            engine,
            {
                "version": 1,
                "operations": [
                    {"op": "identity", "index": 0, "nlevel": [2]},
                    {"op": "store_result", "index": 1, "label": "x", "operand": 0},
                    {"op": "store_result", "index": 2, "label": "x", "operand": 0},
                ],
            },
            "duplicate store_result label",
            directory,
            "duplicate_labels",
        )
    print("PASS engine CLI usage, input, and numerical failure propagation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("compiler")
    parser.add_argument("engine")
    parser.add_argument("fixtures")
    args = parser.parse_args()
    compiler_integration(args.compiler, args.engine, args.fixtures)
    cli_failures(args.engine)


if __name__ == "__main__":
    main()
