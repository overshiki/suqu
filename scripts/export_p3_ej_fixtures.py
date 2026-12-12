#!/usr/bin/env python3
"""Export independently evaluated Ej(phi, ratio) fixtures for Suqu.

The numerical expression is evaluated with NumPy directly and separately
cross-checked against pysuqu's _Ejphi method in development. No QuTiP objects,
pysuqu test stub, or Suqu output is used to construct these expected values.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy

E_CHARGE = scipy.constants.e
HBAR = scipy.constants.hbar


TOLERANCE = {
    "relative": 3e-14,
    "absolute": 3e-14,
    "rationale": "Elementary NumPy/OCaml floating-point functions; allow only last-bit differences.",
}


def ej_phi(ej0, flux, ratio):
    ej0, flux, ratio = np.broadcast_arrays(
        np.asarray(ej0, dtype=float), np.asarray(flux, dtype=float), np.asarray(ratio, dtype=float)
    )
    with np.errstate(all="ignore"):
        return (
            ej0
            * np.abs(np.cos(np.pi * flux))
            * np.sqrt(1 + ((ratio - 1) * np.tan(np.pi * flux) / (ratio + 1)) ** 2)
        )


def encoded_value(value):
    value = np.asarray(value)
    if value.ndim == 0:
        return {"shape": "scalar", "data": float(value)}
    if value.ndim == 1:
        return {"shape": "vector", "data": value.tolist()}
    if value.ndim == 2:
        return {"shape": "matrix", "data": value.tolist()}
    raise ValueError(value.shape)


def case(name, ej0, flux, ratio):
    return {
        "name": name,
        "kind": "ej_phi",
        "ej0": encoded_value(ej0),
        "flux": encoded_value(flux),
        "ratio": encoded_value(ratio),
        "expected": encoded_value(ej_phi(ej0, flux, ratio)),
        "tolerance": TOLERANCE,
    }


def spec_case(name, spec, flux, ratio, ej0):
    return {
        "name": name,
        "kind": "ej_from_spec",
        "spec": spec,
        "expected_flux": encoded_value(flux),
        "expected_ratio": encoded_value(ratio),
        "expected_ej0": encoded_value(ej0),
        "expected": encoded_value(ej_phi(ej0, flux, ratio)) if flux.size else encoded_value(np.array([])),
        "expected_shape_error": flux.size == 0,
        "tolerance": TOLERANCE,
    }


def mixed_spec_case():
    p1_path = Path(__file__).resolve().parents[1] / "tests/fixtures/p1_circuit.json"
    with p1_path.open(encoding="utf-8") as handle:
        p1 = json.load(handle)
    fixture = p1["compiler_integration"]
    spec = fixture["circuit"]
    structure = spec["structure_index"]
    retained = [0, 2]
    flux_matrix = np.asarray(spec["flux"], dtype=float)
    ratio_matrix = np.asarray(spec["junc_ratio"], dtype=float)
    flux = np.diag(
        [flux_matrix[node, node + 1] if kind == 2 else flux_matrix[node, node]
         for kind, node in zip(structure, retained)]
    )
    ratio = np.diag(
        [ratio_matrix[node, node + 1] if kind == 2 else ratio_matrix[node, node]
         for kind, node in zip(structure, retained)]
    )
    mixed_case = next(
        item for item in p1["cases"]
        if item["name"] == "mixed_grounded_floating_python_shape_fixture"
    )
    ej0 = np.asarray(mixed_case["expected"]["ej0"], dtype=float)
    return spec_case("mixed_grounded_floating_projected_ej", spec, flux, ratio, ej0)


def build_fixture():
    return {
        "schema": "suqu.p3-ej-fixtures.v1",
        "provenance": {
            "uses_engine_output_as_reference": False,
            "reference_class": "independent_numpy_scipy",
            "method": "Direct NumPy evaluation of pysuqu's documented Ej(phi,r) expression",
            "imports_pysuqu": False,
            "imports_qutip": False,
            "imports_qutip_test_stub": False,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "python_version": platform.python_version(),
        },
        "cases": [
            case("scalar_zero_flux_unit_ratio", 80.0, 0.0, 1.0),
            case("scalar_asymmetric_junction", 80.0, 0.125, 1.2),
            case("scalar_half_flux_asymmetric", 80.0, 0.5, 1.2),
            case("scalar_negative_flux_asymmetric", 80.0, -0.375, 1.35),
            case("scalar_singular_ratio_is_nan", 80.0, 0.0, -1.0),
            case(
                "vector_flux_and_asymmetry",
                np.array([80.0, 60.0]),
                np.array([0.0, 0.125]),
                np.array([1.0, 1.2]),
            ),
            case(
                "vector_flux_scalar_ratio",
                80.0,
                np.array([0.125, 0.25]),
                1.2,
            ),
            case(
                "scalar_flux_vector_ratio",
                np.array([80.0, 60.0]),
                0.0,
                np.array([1.0, 1.2]),
            ),
            case("empty_vector", np.array([]), np.array([]), np.array([])),
            case(
                "matrix_elementwise_asymmetry",
                np.array([[80.0, 0.0], [0.0, 60.0]]),
                np.array([[0.0, 0.1], [0.125, 0.25]]),
                np.array([[1.0, 1.1], [1.2, 1.3]]),
            ),
            case(
                "matrix_scalar_ratio",
                np.array([[80.0, 0.0], [0.0, 60.0]]),
                np.array([[0.0, 0.125], [0.25, 0.5]]),
                1.2,
            ),
            case("empty_matrix", np.empty((0, 0)), np.empty((0, 0)), np.empty((0, 0))),
            case(
                "scalar_flux_vector_ratio_broadcast_over_matrix",
                np.array([[80.0, 0.0], [0.0, 60.0]]),
                0.0,
                np.array([1.0, 1.2]),
            ),
            spec_case(
                "single_node_scalar_flux_and_ratio",
                {
                    "structure_index": [1],
                    "capacitance": [[80e-15]],
                    "inductance": [[1.2e-9]],
                    "resistance": [[1000.0]],
                    "flux": [[0.125]],
                    "trunc_ener_level": [3],
                    "junc_ratio": [[1.2]],
                },
                np.array([0.125]), np.array(1.2), np.array([[873.8112704245069]]),
            ),
            spec_case(
                "mixed_node_empty_inputs",
                {
                    "structure_index": [1, 2, 1],
                    "capacitance": [[2.0, -0.1, -0.1, -0.1], [-0.1, 2.0, -0.1, -0.1], [-0.1, -0.1, 2.0, -0.1], [-0.1, -0.1, -0.1, 2.0]],
                    "inductance": [[40.0, 90.0, 100.0, 100.0], [90.0, 45.0, 95.0, 100.0], [100.0, 95.0, 50.0, 100.0], [100.0, 100.0, 100.0, 55.0]],
                    "resistance": [[1e20, 11.0, 1e20, 1e20], [11.0, 1e20, 12.0, 1e20], [1e20, 12.0, 1e20, 1e20], [1e20, 1e20, 1e20, 13.0]],
                    "flux": [[]],
                    "trunc_ener_level": [2, 2, 2],
                    "junc_ratio": [[]],
                },
                np.array([]), np.array([]),
                np.diag([280e-9 * 1000.0 / resistance / (2 * E_CHARGE * 1e9)
                         for resistance in (1e20, 12.0, 13.0)]),
            ),
            mixed_spec_case(),
        ],
    }


def normalized_json(fixture):
    return json.dumps(fixture, indent=2, allow_nan=True) + "\n"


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
        default=Path(__file__).resolve().parents[1] / "tests/fixtures/p3_ej.json",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        if numerical_content(checked_in) != numerical_content(json.loads(generated)):
            raise SystemExit(f"Fixture differs from generated numerical content: {args.output}")
        print(f"Ej fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent Ej(phi,r) fixtures: {args.output}")


if __name__ == "__main__":
    main()
