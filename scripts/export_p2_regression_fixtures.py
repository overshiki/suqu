#!/usr/bin/env python3
"""Export an independent compiler -> engine static regression fixture.

The circuit is the nontrivial mixed grounded/floating P1 case. Expected
operator matrices are built directly with NumPy from the IR contract; no
pysuqu, QuTiP, Suqu engine output, or test stub is used as a golden value.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy


TOLERANCE = {
    "relative": 2e-13,
    "absolute": 2e-14,
    "rationale": "Static operations and dense real spectrum; allow cross-library rounding only.",
}


def scalar(value):
    value = complex(value)
    if value.imag == 0.0:
        return value.real
    return {"re": value.real, "im": value.imag}


def matrix(values):
    return [[scalar(value) for value in row] for row in np.asarray(values, dtype=complex)]


def embedded(kind, dimensions, mode):
    annihilation = np.zeros((dimensions[mode], dimensions[mode]), dtype=complex)
    for index in range(1, dimensions[mode]):
        annihilation[index - 1, index] = np.sqrt(index)
    if kind == "annihilation":
        local = annihilation
    elif kind == "creation":
        local = annihilation.conj().T
    elif kind == "number":
        local = np.diag(np.arange(dimensions[mode], dtype=float))
    elif kind == "phase":
        local = annihilation + annihilation.conj().T
    elif kind == "charge":
        local = -0.5j * (annihilation - annihilation.conj().T)
    else:
        raise ValueError(kind)
    result = np.array([[1.0]], dtype=complex)
    for index, dimension in enumerate(dimensions):
        factor = local if index == mode else np.eye(dimension)
        result = np.kron(result, factor)
    return result


def retained_indices(old_dimensions, new_dimensions):
    result = []
    for occupations in np.ndindex(*new_dimensions):
        linear = 0
        for occupation, old_dimension in zip(occupations, old_dimensions):
            linear = linear * old_dimension + occupation
        result.append(linear)
    return result


def build_fixture():
    p1_path = Path(__file__).resolve().parents[1] / "tests/fixtures/p1_circuit.json"
    with p1_path.open(encoding="utf-8") as handle:
        p1 = json.load(handle)
    circuit = p1["compiler_integration"]["circuit"]
    ec = np.asarray(p1["compiler_integration"]["expected_ec"], dtype=float)
    nlevel = circuit["trunc_ener_level"]
    workspace = [level + 8 for level in nlevel]
    charge = embedded("charge", workspace, 0)
    phase = embedded("phase", workspace, len(nlevel) - 1)
    creation = embedded("creation", workspace, 0)
    annihilation = embedded("annihilation", workspace, 0)
    product = creation @ annihilation
    indices = retained_indices(workspace, nlevel)
    truncated_number = product[np.ix_(indices, indices)]
    truncated_charge = charge[np.ix_(indices, indices)]
    truncated_phase = phase[np.ix_(indices, indices)]
    combination = truncated_number + 0.25 * truncated_number + truncated_phase
    return {
        "schema": "suqu.p2-regression-fixtures.v1",
        "provenance": {
            "imports_qutip_test_stub": False,
            "reference_class": "independent_numpy_scipy",
            "method": "Independent NumPy circuit fixture plus documented complex static operations",
            "imports_pysuqu": False,
            "imports_qutip": False,
            "uses_engine_output_as_reference": False,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "python_version": platform.python_version(),
        },
        "compiler_options": ["--static-demo"],
        "circuit": circuit,
        "nlevel": nlevel,
        "workspace_nlevel": workspace,
        "expected": {
            "ec_eigenvalues": {
                "kind": "spectrum",
                "eigenvalues": np.linalg.eigvalsh(ec).tolist(),
            },
            "charge_workspace_mode_0": {"kind": "matrix", "data": matrix(charge)},
            "phase_workspace_last_mode": {"kind": "matrix", "data": matrix(phase)},
            "creation_annihilation_workspace": {"kind": "matrix", "data": matrix(product)},
            "number_after_truncation": {"kind": "matrix", "data": matrix(truncated_number)},
            "charge_after_truncation": {"kind": "matrix", "data": matrix(truncated_charge)},
            "scaled_charge_after_truncation": {
                "kind": "matrix", "data": matrix((0.5 - 0.75j) * truncated_charge)
            },
            "static_linear_combination": {"kind": "matrix", "data": matrix(combination)},
            "complex_static_combination": {
                "kind": "matrix", "data": matrix(0.5j * combination)
            },
            "identity_tensor_number": {
                "kind": "matrix",
                "data": matrix(np.kron(np.eye(int(np.prod(nlevel))), truncated_number)),
            },
        },
        "tolerance": TOLERANCE,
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parents[1] / "tests/fixtures/p2_regression.json",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        if numerical_content(checked_in) != numerical_content(json.loads(generated)):
            raise SystemExit(f"Fixture differs from generated numerical content: {args.output}")
        print(f"Compiler regression fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent compiler static regression fixture: {args.output}")


if __name__ == "__main__":
    main()
