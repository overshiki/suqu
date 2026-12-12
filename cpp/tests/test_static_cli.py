#!/usr/bin/env python3
"""End-to-end JSON CLI check for the independently generated static IR fixture."""

import argparse
import json
import subprocess
import tempfile


def scalar(value):
    if isinstance(value, (int, float)):
        return float(value)
    return complex(float(value["re"]), float(value["im"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine")
    parser.add_argument("fixtures")
    args = parser.parse_args()
    with open(args.fixtures, encoding="utf-8") as handle:
        fixture = json.load(handle)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8") as handle:
        json.dump(fixture["program"], handle)
        handle.flush()
        result = subprocess.run([args.engine, handle.name], text=True, capture_output=True)
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    actual = json.loads(result.stdout)
    tolerance = fixture["tolerance"]
    for label, expected in fixture["expected"].items():
        assert expected["kind"] == "matrix"
        expected_matrix = [[scalar(value) for value in row] for row in expected["data"]]
        actual_matrix = [[scalar(value) for value in row] for row in actual[label]]
        assert len(actual_matrix) == len(expected_matrix), label
        for expected_row, actual_row in zip(expected_matrix, actual_matrix):
            assert len(actual_row) == len(expected_row), label
            for expected_value, actual_value in zip(expected_row, actual_row):
                allowed = tolerance["absolute"] + tolerance["relative"] * max(
                    abs(expected_value), abs(actual_value)
                )
                assert abs(expected_value - actual_value) <= allowed, (
                    label, expected_value, actual_value
                )
    print(f"CLI static outputs match all {len(actual)} NumPy references")


if __name__ == "__main__":
    main()
