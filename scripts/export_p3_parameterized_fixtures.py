#!/usr/bin/env python3
"""Export independent parameterized-rebuild benchmark references.

Uses NumPy/SciPy equations from the pysuqu parameterized benchmark, without
importing pysuqu, QuTiP, test stubs, caches, or Suqu engine output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from export_p3_hamiltonian_fixtures import assemble, matrix
from export_p3_ej_fixtures import ej_phi


TOLERANCE = {
    "relative": 3e-12,
    "absolute": 3e-11,
    "rationale": "Independent energy matrices, eigenvalues, and complete Eigen-basis Hamiltonian comparison.",
}


def circuit_values(spec):
    e, hbar = scipy.constants.e, scipy.constants.hbar
    structure = spec["structure_index"]
    capacitance = np.asarray(spec["capacitance"], dtype=float)
    inductance = np.asarray(spec["inductance"], dtype=float)
    resistance = np.asarray(spec["resistance"], dtype=float)
    capac = -capacitance.copy()
    induc = -1 / inductance
    for node in range(len(capac)):
        capac[node, node] = -capac[node].sum()
        induc[node, node] = -induc[node].sum()
    ec = e**2 * np.linalg.inv(capac) / (2 * hbar * 1e9)
    el = (hbar / e)**2 * induc / (4 * hbar * 1e9)
    retained = []
    node = 0
    for kind in structure:
        retained.append(node)
        node += kind
    if structure == [2, 1]:
        transform = np.array([[1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        ec = transform @ ec @ transform.T
        inverse = np.linalg.inv(transform)
        el = inverse.T @ el @ inverse
    retained_indices = np.ix_(retained, retained)
    ec, el = ec[retained_indices], el[retained_indices]
    ej0_full = 280e-9 * 1000.0 / resistance / (2 * e * 1e9)
    ej0 = np.diag([
        ej0_full[node, node + 1] if kind == 2 else ej0_full[node, node]
        for kind, node in zip(structure, retained)
    ])
    return ec, el, ej0


def projected(spec, value):
    structure = spec["structure_index"]
    retained = []
    node = 0
    for kind in structure:
        retained.append(node)
        node += kind
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        return np.full(len(retained), float(array))
    if array.size == 0:
        return np.array([])
    if array.ndim == 1:
        return array.copy()
    return np.diag([
        array[node, node + 1] if kind == 2 else array[node, node]
        for kind, node in zip(structure, retained)
    ])


def snapshot(spec):
    ec, el, ej0 = circuit_values(spec)
    flux = projected(spec, spec["flux"])
    ratio = projected(spec, spec["junc_ratio"])
    ej = ej_phi(ej0, flux, ratio)
    hamiltonian = assemble(spec["trunc_ener_level"], np.zeros(len(spec["structure_index"])), ec, el, ej)
    eigenvalues = np.linalg.eigvalsh(ej)
    return {
        "spec": spec,
        "ec": matrix(ec), "el": matrix(el), "ej0": matrix(ej0), "ej": matrix(ej),
        "ej_eigenvalues": eigenvalues.tolist(),
        "hamiltonian": hamiltonian["hamiltonian_2pi_GHz"],
        "tolerance": TOLERANCE,
    }


def patched(base, patch):
    spec = dict(base)
    names = {"capac": "capacitance", "induc": "inductance", "resis": "resistance"}
    for name, value in patch.items():
        spec[names.get(name, name)] = value
    return spec


def build_fixture():
    base = {
        "structure_index": [2, 1],
        "capacitance": [[1.8, -0.25, -0.1], [-0.25, 1.6, -0.15], [-0.1, -0.15, 1.4]],
        "inductance": [[40.0, 90.0, 100.0], [90.0, 45.0, 95.0], [100.0, 95.0, 50.0]],
        "resistance": [[1e20, 11.0, 1e20], [11.0, 1e20, 12.0], [1e20, 12.0, 13.0]],
        "flux": [[0.0, 0.17, 0.0], [0.17, 0.0, 0.0], [0.0, 0.0, 0.09]],
        "trunc_ener_level": [2, 2],
        "junc_ratio": [[1.0, 1.15, 0.0], [1.15, 1.0, 0.0], [0.0, 0.0, 1.05]],
    }
    element_patch = {
        "capac": [[1.8, -0.25, -0.1], [-0.25, 1.6, -0.15], [-0.1, -0.15, 1.4]],
        "induc": [[40.0, 90.0, 100.0], [90.0, 45.0, 95.0], [100.0, 95.0, 50.0]],
        "resis": [[1e20, 11000.0, 1e20], [11000.0, 1e20, 12000.0], [1e20, 12000.0, 13000.0]],
        "flux": [[0.17, 0.0, 0.0], [0.0, 0.0, 0.09], [0.0, 0.0, 0.0]],
        "junc_ratio": [[1.15, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.05]],
    }
    rebuilt_spec = patched(base, element_patch)
    scalar_spec = patched(rebuilt_spec, {"flux": 0.08})
    vector_spec = patched(rebuilt_spec, {"flux": [0.06, 0.03]})
    flux_sweep = [0.03, 0.06, 0.09]
    return {
        "schema": "suqu.p3-parameterized-fixtures.v1",
        "provenance": {
            "reference_class": "independent_numpy_scipy",
            "method": "Independent NumPy/SciPy evaluation of the pysuqu parameterized benchmark equations",
            "imports_pysuqu": False,
            "imports_qutip": False,
            "imports_qutip_test_stub": False,
            "uses_cache": False,
            "uses_engine_output_as_reference": False,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "python_version": platform.python_version(),
        },
        "base_spec": base,
        "element_patch": element_patch,
        "element_rebuild": snapshot(rebuilt_spec),
        "scalar_flux_rebuild": snapshot(scalar_spec),
        "vector_flux_rebuild": snapshot(vector_spec),
        "flux_sweep": flux_sweep,
        "flux_sweep_expected": [snapshot(patched(rebuilt_spec, {"flux": flux})) for flux in flux_sweep],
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
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "tests/fixtures/p3_parameterized.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        if numerical_content(checked_in) != numerical_content(json.loads(generated)):
            raise SystemExit(f"Fixture differs from generated numerical content: {args.output}")
        print(f"Parameterized rebuild fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent parameterized rebuild fixtures: {args.output}")


if __name__ == "__main__":
    main()
