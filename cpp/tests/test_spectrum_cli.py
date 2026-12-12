#!/usr/bin/env python3
"""Check the public engine CLI against checked-in SciPy spectrum fixtures.

This test uses Python only as a JSON test harness. Expected numerical values
are read from the independently generated fixture; pysuqu and QuTiP are never
imported. The normal C++ suite performs the more detailed residual and
orthogonality checks without requiring Python.
"""

import argparse
import json
import subprocess
import tempfile


def scalar(value):
    if isinstance(value, (int, float)):
        return float(value)
    return complex(float(value["re"]), float(value["im"]))


def close(expected, actual, tolerance, label):
    error = abs(expected - actual)
    scale = max(abs(expected), abs(actual))
    allowed = tolerance["absolute"] + tolerance["relative"] * scale
    if error > allowed:
        raise AssertionError(f"{label}: {expected} != {actual}; error {error} > {allowed}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine")
    parser.add_argument("fixtures")
    args = parser.parse_args()
    with open(args.fixtures, encoding="utf-8") as handle:
        fixture = json.load(handle)
    for case in fixture["cases"]:
        label = 'complex "spectrum"\n\\test'
        program = {
            "version": 1,
            "operations": [
                {"op": "diagonalize", "index": 0, "matrix": case["matrix"]},
                {"op": "store_result", "index": 1, "label": label, "operand": 0},
            ],
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8") as handle:
            json.dump(program, handle)
            handle.flush()
            result = subprocess.run(
                [args.engine, handle.name],
                text=True,
                capture_output=True,
            )
        if result.returncode != 0:
            raise AssertionError(f"{case['name']}: {result.stderr}")
        result_object = json.loads(result.stdout)
        spectrum = result_object[label]
        for index, (expected, actual) in enumerate(
            zip(case["eigenvalues"], spectrum["eigenvalues"], strict=True)
        ):
            close(expected, actual, case["tolerance"], f"{case['name']}/eigenvalue[{index}]")
        if len(spectrum["eigenvectors"]) != len(case["eigenvectors"]):
            raise AssertionError(f"{case['name']}: wrong eigenvector row count")
        print(f"CLI PASS {case['name']}")


if __name__ == "__main__":
    main()
