#!/usr/bin/env python3
"""Export grounded/floating transmon spectrum references from NumPy/SciPy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy
import scipy.linalg

from export_p3_hamiltonian_fixtures import assemble, matrix, scalar
from export_p3_ej_fixtures import ej_phi


TOLERANCE = {
    "relative": 2e-12,
    "absolute": 2e-11,
    "rationale": "Dense complex Hermitian eigensystem comparison; eigenvectors also require residual and orthogonality tests.",
}


def spectrum_case(name, spec):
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
    if structure == [2]:
        transform = np.array([[1.0, -1.0], [1.0, 1.0]])
        ec = transform @ ec @ transform.T
        inverse = np.linalg.inv(transform)
        el = inverse.T @ el @ inverse
        ec = np.array([[ec[0, 0]]])
        el = np.array([[el[0, 0]]])
        ej0 = np.array([[280e-9 * 1000 / resistance[0, 1] / (2 * e * 1e9)]])
        flux = np.array([[spec["flux"][0][1]]])
        ratio = np.array([[spec["junc_ratio"][0][1]]])
    else:
        ej0 = np.array([[280e-9 * 1000 / resistance[0, 0] / (2 * e * 1e9)]])
        flux = np.array([[spec["flux"][0][0]]])
        ratio = np.array([[spec["junc_ratio"][0][0]]])
    ej = ej_phi(ej0, flux, ratio)
    nlevel = spec["trunc_ener_level"]
    expected_matrices = assemble(nlevel, [0.0], ec, el, ej)
    hamiltonian = np.array(
        [[scalar(value) for value in row] for row in expected_matrices["hamiltonian_2pi_GHz"]],
        dtype=complex,
    )
    eigenvalues, eigenvectors = scipy.linalg.eigh(hamiltonian)
    relative = eigenvalues - eigenvalues[0]
    return {
        "name": name,
        "spec": spec,
        "nlevel": nlevel,
        "ec": ec.tolist(), "el": el.tolist(), "ej": ej.tolist(),
        "hamiltonian": matrix(hamiltonian),
        "absolute_eigenvalues": eigenvalues.tolist(),
        "relative_eigenvalues": relative.tolist(),
        "f01_GHz": float(relative[1] / (2 * np.pi)),
        "anharmonicity_GHz": float((relative[2] - 2 * relative[1]) / (2 * np.pi)),
        "eigenvectors": matrix(eigenvectors),
        "selected_eigenstate_index": min(3, len(eigenvalues) - 1),
        "tolerance": TOLERANCE,
    }


def build_fixture():
    grounded = {
        "structure_index": [1],
        "capacitance": [[80e-15]],
        "inductance": [[1e20]],
        "resistance": [[10000.0]],
        "flux": [[0.125]],
        "trunc_ener_level": [3],
        "junc_ratio": [[1.2]],
    }
    floating = {
        "structure_index": [2],
        "capacitance": [[110e-15, 8e-15], [8e-15, 125e-15]],
        "inductance": [[1e20, 1e20], [1e20, 1e20]],
        "resistance": [[1e20, 9500.0], [9500.0, 1e20]],
        "flux": [[0.0, 0.2], [0.2, 0.0]],
        "trunc_ener_level": [5],
        "junc_ratio": [[1.0, 1.1], [1.1, 1.0]],
    }
    return {
        "schema": "suqu.p3-spectrum-fixtures.v1",
        "provenance": {
            "reference_class": "independent_numpy_scipy",
            "method": "Independent NumPy Hamiltonian assembly followed by scipy.linalg.eigh",
            "imports_pysuqu": False,
            "imports_qutip": False,
            "imports_qutip_test_stub": False,
            "uses_engine_output_as_reference": False,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "python_version": platform.python_version(),
        },
        "cases": [
            spectrum_case("grounded_transmon_spectrum", grounded),
            spectrum_case("floating_transmon_spectrum", floating),
        ],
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
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "tests/fixtures/p3_spectrum.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        if numerical_content(checked_in) != numerical_content(json.loads(generated)):
            raise SystemExit(f"Fixture differs from generated numerical content: {args.output}")
        print(f"Transmon spectrum fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent transmon spectrum fixtures: {args.output}")


if __name__ == "__main__":
    main()
