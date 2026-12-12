#!/usr/bin/env python3
"""Export independent NumPy references for Suqu's static IR operations.

The fixture contains an executable IR program and matrices computed directly
from the operator/tensor/truncation definitions. It never imports pysuqu,
QuTiP, or their test stubs.

    python3 scripts/export_p2_static_fixtures.py
    python3 scripts/export_p2_static_fixtures.py --check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy


TOLERANCE = {
    "relative": 2e-14,
    "absolute": 2e-14,
    "rationale": "Exact or elementary floating-point static operations; allow only final rounding differences.",
}


def scalar(value):
    value = complex(value)
    if value.imag == 0.0:
        return value.real
    return {"re": value.real, "im": value.imag}


def matrix(values):
    return [[scalar(value) for value in row] for row in np.asarray(values, dtype=complex)]


def local(kind, dimension):
    annihilation = np.zeros((dimension, dimension), dtype=complex)
    for index in range(1, dimension):
        annihilation[index - 1, index] = np.sqrt(index)
    if kind == "annihilation":
        return annihilation
    if kind == "creation":
        return annihilation.conj().T
    if kind == "number":
        return np.diag(np.arange(dimension, dtype=float))
    if kind == "phase":
        return annihilation + annihilation.conj().T
    if kind == "charge":
        return -0.5j * (annihilation - annihilation.conj().T)
    if kind == "identity":
        return np.eye(dimension)
    raise ValueError(kind)


def embedded(kind, dimensions, mode):
    result = np.array([[1.0]])
    for index, dimension in enumerate(dimensions):
        factor = local(kind, dimension) if index == mode else np.eye(dimension)
        result = np.kron(result, factor)
    return result


def retained_indices(old_dimensions, new_dimensions):
    indices = []
    for new_occupations in np.ndindex(*new_dimensions):
        linear = 0
        for occupation, old_dimension in zip(new_occupations, old_dimensions):
            linear = linear * old_dimension + occupation
        indices.append(linear)
    return indices


def build_fixture():
    operations = []
    expected = {}

    def store(label, operation, values):
        operation = dict(operation)
        operation["index"] = len(operations)
        operations.append(operation)
        store_operation = {
            "op": "store_result",
            "index": len(operations),
            "label": label,
            "operand": operation["index"],
        }
        operations.append(store_operation)
        expected[label] = {"kind": "matrix", "data": matrix(values)}
        return operation["index"]

    operator_dimensions = [4, 2, 3]
    for kind in ("annihilation", "creation", "number", "phase", "charge", "identity"):
        store(
            f"{kind}_mode_1",
            {
                "op": "build_operator",
                "kind": kind,
                "nlevel": operator_dimensions,
                "qubit_index": 1,
            },
            embedded(kind, operator_dimensions, 1),
        )
    store(
        "charge_mode_0",
        {"op": "build_operator", "kind": "charge", "nlevel": [4, 2, 3], "qubit_index": 0},
        embedded("charge", [4, 2, 3], 0),
    )
    store(
        "phase_mode_2",
        {"op": "build_operator", "kind": "phase", "nlevel": [4, 2, 3], "qubit_index": 2},
        embedded("phase", [4, 2, 3], 2),
    )
    store("tensor_identity", {"op": "identity", "nlevel": [2, 3, 2]}, np.eye(12))

    creation = store(
        "local_creation",
        {"op": "build_operator", "kind": "creation", "nlevel": [4], "qubit_index": 0},
        local("creation", 4),
    )
    annihilation = store(
        "local_annihilation",
        {"op": "build_operator", "kind": "annihilation", "nlevel": [4], "qubit_index": 0},
        local("annihilation", 4),
    )
    store(
        "creation_annihilation_product",
        {"op": "matmul", "operands": [creation, annihilation]},
        local("creation", 4) @ local("annihilation", 4),
    )
    store(
        "matmul_single_operand_copy",
        {"op": "matmul", "operands": [creation]},
        local("creation", 4),
    )
    phase_two = store(
        "complex_phase_two",
        {"op": "build_operator", "kind": "phase", "nlevel": [2], "qubit_index": 0},
        local("phase", 2),
    )
    scaled = store(
        "complex_phase_scaled",
        {"op": "scale", "operand": phase_two, "factor": scalar(0.5 - 1j)},
        (0.5 - 1j) * local("phase", 2),
    )
    store(
        "complex_linear_combination",
        {"op": "add", "operands": [phase_two, scaled, phase_two]},
        (2.5 - 1j) * local("phase", 2),
    )
    store(
        "add_single_operand_copy",
        {"op": "add", "operands": [phase_two]},
        local("phase", 2),
    )

    kron_left = store(
        "kron_left",
        {"op": "build_operator", "kind": "phase", "nlevel": [2], "qubit_index": 0},
        local("phase", 2),
    )
    kron_right = store(
        "kron_right",
        {"op": "build_operator", "kind": "number", "nlevel": [3], "qubit_index": 0},
        local("number", 3),
    )
    store(
        "kronecker_phase_number",
        {"op": "kronecker_product", "operands": [kron_left, kron_right]},
        np.kron(local("phase", 2), local("number", 3)),
    )
    store(
        "kronecker_single_operand_copy",
        {"op": "kronecker_product", "operands": [kron_left]},
        local("phase", 2),
    )

    workspace_dimensions = [4, 3]
    final_dimensions = [2, 2]
    creation_workspace = store(
        "workspace_creation",
        {
            "op": "build_operator",
            "kind": "creation",
            "nlevel": workspace_dimensions,
            "qubit_index": 0,
        },
        embedded("creation", workspace_dimensions, 0),
    )
    annihilation_workspace = store(
        "workspace_annihilation",
        {
            "op": "build_operator",
            "kind": "annihilation",
            "nlevel": workspace_dimensions,
            "qubit_index": 0,
        },
        embedded("annihilation", workspace_dimensions, 0),
    )
    workspace_product = store(
        "workspace_product",
        {"op": "matmul", "operands": [creation_workspace, annihilation_workspace]},
        embedded("creation", workspace_dimensions, 0)
        @ embedded("annihilation", workspace_dimensions, 0),
    )
    indices = retained_indices(workspace_dimensions, final_dimensions)
    truncated = (
        embedded("creation", workspace_dimensions, 0)
        @ embedded("annihilation", workspace_dimensions, 0)
    )[np.ix_(indices, indices)]
    store(
        "truncated_workspace_product",
        {
            "op": "truncate",
            "operand": workspace_product,
            "old_nlevel": workspace_dimensions,
            "new_nlevel": final_dimensions,
        },
        truncated,
    )
    store(
        "truncate_noop",
        {
            "op": "truncate",
            "operand": workspace_product,
            "old_nlevel": workspace_dimensions,
            "new_nlevel": workspace_dimensions,
        },
        embedded("creation", workspace_dimensions, 0)
        @ embedded("annihilation", workspace_dimensions, 0),
    )

    return {
        "schema": "suqu.p2-static-fixtures.v1",
        "provenance": {
            "imports_qutip_test_stub": False,
            "uses_engine_output_as_reference": False,
            "reference_class": "independent_numpy_scipy",
            "method": "Independent NumPy construction of documented operator, tensor, and truncation equations",
            "imports_pysuqu": False,
            "imports_qutip": False,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "python_version": platform.python_version(),
        },
        "tolerance": TOLERANCE,
        "program": {"version": 1, "operations": operations},
        "expected": expected,
    }


def normalized_json(fixture):
    return json.dumps(fixture, indent=2, allow_nan=False) + "\n"


def numerical_content(document):
    document = dict(document)
    provenance = dict(document["provenance"])
    for key in ("numpy_version", "scipy_version", "python_version"):
        provenance.pop(key, None)
    document["provenance"] = provenance
    return document


def main():
    default_path = Path(__file__).resolve().parents[1] / "tests/fixtures/p2_static.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=default_path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        if numerical_content(checked_in) != numerical_content(json.loads(generated)):
            raise SystemExit(f"Fixture differs from generated numerical content: {args.output}")
        print(f"Static fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent static-operation fixtures: {args.output}")


if __name__ == "__main__":
    main()
