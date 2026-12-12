#!/usr/bin/env python3
"""Export independent Eigen-basis Hamiltonian references.

This module evaluates the documented equations with NumPy, independently of
Suqu and without importing pysuqu or QuTiP. Development checks separately
compare representative results with pysuqu's real numerical implementation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from export_p3_ej_fixtures import ej_phi


TOLERANCE = {
    "relative": 2e-12,
    "absolute": 2e-11,
    "rationale": "Products through eighth power and mixed-node matrix assembly; allow dense floating-point rounding.",
}


def scalar(value):
    value = complex(value)
    if value.imag == 0.0:
        return value.real
    return {"re": value.real, "im": value.imag}


def matrix(values):
    return [[scalar(value) for value in row] for row in np.asarray(values, dtype=complex)]


def local_operators(dimension):
    a = np.zeros((dimension, dimension), dtype=complex)
    for index in range(1, dimension):
        a[index - 1, index] = np.sqrt(index)
    return {
        "number": np.diag(np.arange(dimension, dtype=float)),
        "phase": a + a.conj().T,
        "charge": -0.5j * (a - a.conj().T),
        "identity": np.eye(dimension),
    }


def embedded(local, dimensions, mode):
    result = np.array([[1.0]], dtype=complex)
    for index, dimension in enumerate(dimensions):
        factor = local if index == mode else np.eye(dimension)
        result = np.kron(result, factor)
    return result


def indices(old_dimensions, new_dimensions):
    return [
        np.ravel_multi_index(occupation, old_dimensions)
        for occupation in np.ndindex(*new_dimensions)
    ]


def assemble(nlevel, charges, ec, el, ej):
    nlevel = list(nlevel)
    ec, el, ej = np.asarray(ec, dtype=float), np.asarray(el, dtype=float), np.asarray(ej, dtype=float)
    charges = np.asarray(charges, dtype=float)
    workspace = [level + 8 for level in nlevel]
    count = len(nlevel)
    identity = np.eye(int(np.prod(workspace)))
    number, phase, charge = [], [], []
    ns_scale, phi_scale = np.zeros(count), np.zeros(count)
    for mode in range(count):
        local = local_operators(workspace[mode])
        number.append(embedded(local["number"], workspace, mode))
        phase.append(embedded(local["phase"], workspace, mode))
        charge.append(embedded(local["charge"], workspace, mode))
        ns_scale[mode] = ((el[mode, mode] + ej[mode, mode]) / (2 * ec[mode, mode])) ** 0.25
        phi_scale[mode] = np.sqrt(4 * ec[mode, mode] / np.sqrt(8 * ec[mode, mode] * (el[mode, mode] + ej[mode, mode])))
    hamil_0 = np.zeros_like(identity, dtype=complex)
    hamil_high = np.zeros_like(identity, dtype=complex)
    for mode in range(count):
        phi = phi_scale[mode] * phase[mode]
        phi4 = np.linalg.matrix_power(phi, 4)
        harmonic = np.sqrt(8 * ec[mode, mode] * (el[mode, mode] + ej[mode, mode]))
        hamil_0 += harmonic * number[mode] - ej[mode, mode] / 24 * phi4
        hamil_high += ej[mode, mode] / 720 * np.linalg.matrix_power(phi, 6) - ej[mode, mode] / 40320 * np.linalg.matrix_power(phi, 8)
    hamil_c = np.zeros_like(identity, dtype=complex)
    hamil_l = np.zeros_like(identity, dtype=complex)
    hamil_j = np.zeros_like(identity, dtype=complex)
    for left in range(count):
        for right in range(left + 1, count):
            if ec[left, right] + ec[right, left] != 0:
                # n_s[i] = ns_scale[i]*charge_op[i] - ng[i]*I; pair coefficient 4*(Ec_ij+Ec_ji).
                pair_ec = ec[left, right] + ec[right, left]
                ns_left = ns_scale[left] * charge[left] - charges[left] * identity
                ns_right = ns_scale[right] * charge[right] - charges[right] * identity
                hamil_c += 4 * pair_ec * ns_left @ ns_right
            if el[left, right] != 0:
                hamil_l += el[left, right] * (phi_scale[left] * phase[left]) @ (phi_scale[right] * phase[right])
            if ej[left, right] != 0:
                delta = phi_scale[left] * phase[left] - phi_scale[right] * phase[right]
                delta2, delta4 = delta @ delta, np.linalg.matrix_power(delta, 4)
                hamil_j += (
                    ej[left, right] / 2 * delta2
                    - ej[left, right] / 24 * delta4
                    + ej[left, right] / 720 * np.linalg.matrix_power(delta, 6)
                    - ej[left, right] / 40320 * np.linalg.matrix_power(delta, 8)
                )
    workspace_total = hamil_0 + hamil_high + hamil_c + hamil_l + hamil_j
    keep = indices(workspace, nlevel)
    truncated = workspace_total[np.ix_(keep, keep)]
    return {
        "hamil_0_2pi_GHz": matrix(hamil_0),
        "hamil_high_2pi_GHz": matrix(hamil_high),
        "hamiltonian_workspace_2pi_GHz": matrix(workspace_total),
        "hamiltonian_2pi_GHz": matrix(truncated),
        **({"hamil_c_2pi_GHz": matrix(hamil_c)} if np.any(hamil_c) else {}),
        **({"hamil_l_2pi_GHz": matrix(hamil_l)} if np.any(hamil_l) else {}),
        **({"hamil_j_2pi_GHz": matrix(hamil_j)} if np.any(hamil_j) else {}),
    }


def grounded_case():
    spec = {
        "structure_index": [1],
        "capacitance": [[80e-15]],
        "inductance": [[1e20]],
        "resistance": [[10000.0]],
        "flux": [[0.125]],
        "trunc_ener_level": [3],
        "junc_ratio": [[1.2]],
    }
    e = scipy.constants.e
    hbar = scipy.constants.hbar
    ec = np.array([[e**2 / spec["capacitance"][0][0] / (2 * hbar * 1e9)]])
    el = np.array([[(hbar / e)**2 / spec["inductance"][0][0] / (4 * hbar * 1e9)]])
    ej0 = 280e-9 * 1000.0 / spec["resistance"][0][0] / (2 * e * 1e9)
    ej = np.array([[ej_phi(ej0, 0.125, 1.2)]])
    return {
        "name": "grounded_transmon_full_cosine_expansion",
        "spec": spec,
        "charges": [0.0],
        "nlevel": [3],
        "ec": ec.tolist(), "el": el.tolist(), "ej": ej.tolist(),
        "expected": assemble([3], [0.0], ec, el, ej),
        "tolerance": TOLERANCE,
    }


def coupled_case():
    # Two grounded modes with all pair couplings nonzero. These physically
    # scaled matrices are independently constructed for numerical parity.
    spec = {
        "structure_index": [1, 1],
        "capacitance": [[1e-12, -2e-14], [-2e-14, 1.1e-12]],
        "inductance": [[1e20, 5e-9], [5e-9, 1e20]],
        "resistance": [[10000.0, 15000.0], [15000.0, 12000.0]],
        "flux": [[0.1, 0.2], [0.2, -0.05]],
        "trunc_ener_level": [2, 3],
        "junc_ratio": [[1.1, 1.25], [1.25, 1.3]],
    }
    e, hbar = scipy.constants.e, scipy.constants.hbar
    capacitance = np.asarray(spec["capacitance"])
    inductance = np.asarray(spec["inductance"])
    resistance = np.asarray(spec["resistance"])
    capac = -capacitance.copy()
    induc = -1 / inductance
    for mode in range(2):
        capac[mode, mode] = -capac[mode].sum()
        induc[mode, mode] = -induc[mode].sum()
    ec = e**2 * np.linalg.inv(capac) / (2 * hbar * 1e9)
    el = (hbar / e)**2 * induc / (4 * hbar * 1e9)
    ej0 = np.diag(np.diag(280e-9 * 1000.0 / resistance / (2 * e * 1e9)))
    flux = np.diag(np.diag(np.asarray(spec["flux"])))
    ratio = np.diag(np.diag(np.asarray(spec["junc_ratio"])))
    ej = ej_phi(ej0, flux, ratio)
    return {
        "name": "two_grounded_modes_all_couplings_and_offsets",
        "spec": spec,
        "charges": [0.2, -0.15],
        "nlevel": [2, 3],
        "ec": ec.tolist(), "el": el.tolist(), "ej": ej.tolist(),
        "expected": assemble([2, 3], [0.2, -0.15], ec, el, ej),
        "tolerance": TOLERANCE,
    }


def build_fixture():
    return {
        "schema": "suqu.p3-hamiltonian-fixtures.v1",
        "provenance": {
            "reference_class": "independent_numpy_scipy",
            "method": "Independent NumPy Eigen-basis assembly including phase/charge scaling, cosine powers, offsets, and pair terms",
            "imports_pysuqu": False,
            "imports_qutip": False,
            "imports_qutip_test_stub": False,
            "uses_engine_output_as_reference": False,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "python_version": platform.python_version(),
        },
        "cases": [grounded_case(), coupled_case()],
        "direct_model_case": {
            "name": "direct_two_mode_josephson_pair_and_offsets",
            "nlevel": [2, 2],
            "charges": [0.2, -0.15],
            "ec": [[0.25, 0.025], [0.025, 0.2]],
            "el": [[2.0, 0.08], [0.08, 1.8]],
            "ej": [[60.0, 1.5], [1.5, 50.0]],
            "expected": assemble(
                [2, 2], [0.2, -0.15],
                [[0.25, 0.025], [0.025, 0.2]],
                [[2.0, 0.08], [0.08, 1.8]],
                [[60.0, 1.5], [1.5, 50.0]],
            ),
            "tolerance": TOLERANCE,
            # Filled by a separate, deterministic IR fixture emitted from the
            # OCaml Hamiltonian builder; numerical expected values above are
            # always generated independently here.
        },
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
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "tests/fixtures/p3_hamiltonian.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        if numerical_content(checked_in) != numerical_content(json.loads(generated)):
            raise SystemExit(f"Fixture differs from generated numerical content: {args.output}")
        print(f"Hamiltonian fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent Eigen-basis Hamiltonian fixtures: {args.output}")


if __name__ == "__main__":
    main()
