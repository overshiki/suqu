#!/usr/bin/env python3
"""Export independently computed P1 circuit fixtures for Suqu.

This script intentionally does not import pysuqu or qutip.  Expected values
are evaluated from the documented circuit equations using NumPy linear algebra
and SciPy physical constants.  Consequently, they are independent numerical
references, not values copied from the Python implementation or its test stub.

Run from any directory:
    python3 scripts/export_p1_fixtures.py

Optional arguments:
    --check    Verify that checked-in fixtures are reproducible; write nothing.
    --output   Destination JSON file (default: tests/fixtures/p1_circuit.json).

The checked-in fixture allows dune test to run without Python.  Regeneration
requires Python 3, NumPy, and SciPy.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
import sys

try:
    import numpy as np
    import scipy
    from scipy.constants import e as E_CHARGE
    from scipy.constants import hbar as HBAR
except ImportError as exc:
    raise SystemExit(
        "Fixture generation requires NumPy and SciPy. "
        "The checked-in JSON can be tested without either package."
    ) from exc


TOLERANCE = {
    "relative": 2e-12,
    "absolute": 1e-30,
    "rationale": "Permit small matrix-operation rounding differences, not unit or formula changes.",
}
ENERGY_UNITS = "2*pi*GHz"
CRITICAL_CURRENT_A = 280e-9
REFERENCE_RESISTANCE_OHM = 1000.0


def matrix(values) -> list[list[float]]:
    """Return ordinary finite JSON floats, rejecting accidental complex values."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"Expected a matrix, got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Fixture matrices must contain only finite values")
    return array.tolist()


def maxwell_matrices(capacitance, inductance):
    capacitance = np.asarray(capacitance, dtype=float)
    inductance = np.asarray(inductance, dtype=float)
    capacitance_maxwell = -capacitance.copy()
    inductance_maxwell = -1.0 / inductance
    for diagonal in range(capacitance.shape[0]):
        capacitance_maxwell[diagonal, diagonal] = -capacitance_maxwell[diagonal].sum()
        inductance_maxwell[diagonal, diagonal] = -inductance_maxwell[diagonal].sum()
    return capacitance_maxwell, inductance_maxwell


def retain_nodes(structure):
    nodes = []
    node = 0
    for kind in structure:
        if kind not in (1, 2):
            raise ValueError(f"Unsupported structure entry {kind}")
        nodes.append(node)
        node += kind
    return nodes


def project_retained_diagonal(values, structure, retained):
    values = np.asarray(values, dtype=float)
    result = np.zeros((len(retained), len(retained)), dtype=float)
    for index, (kind, node) in enumerate(zip(structure, retained)):
        result[index, index] = values[node, node + 1] if kind == 2 else values[node, node]
    return result


def energy_fixture(name, structure, capacitance, inductance, resistance):
    capacitance = np.asarray(capacitance, dtype=float)
    inductance = np.asarray(inductance, dtype=float)
    resistance = np.asarray(resistance, dtype=float)
    retained = retain_nodes(structure)
    capacitance_maxwell, inductance_maxwell = maxwell_matrices(capacitance, inductance)

    ec_full = E_CHARGE**2 * np.linalg.inv(capacitance_maxwell) / (2 * HBAR * 1e9)
    el_full = (HBAR / E_CHARGE) ** 2 * inductance_maxwell / (4 * HBAR * 1e9)
    s_matrix = np.asarray(
        [
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
        if structure == [2, 1]
        else [[1.0]]
    )
    ec_full = s_matrix @ ec_full @ s_matrix.T
    s_inverse = np.linalg.inv(s_matrix)
    el_full = s_inverse.T @ el_full @ s_inverse
    retained_indices = np.ix_(retained, retained)
    ec = ec_full[retained_indices]
    el = el_full[retained_indices]

    critical_current = CRITICAL_CURRENT_A * REFERENCE_RESISTANCE_OHM / resistance
    ej_full = critical_current * HBAR / (2 * E_CHARGE * HBAR * 1e9)
    ej0 = project_retained_diagonal(ej_full, structure, retained)

    return {
        "name": name,
        "kind": "circuit_matrices",
        "structure_index": structure,
        "input": {
            "capacitance": matrix(capacitance),
            "inductance": matrix(inductance),
            "resistance": matrix(resistance),
        },
        "expected": {
            "maxwell_capac": matrix(capacitance_maxwell),
            "maxwell_induc": matrix(inductance_maxwell),
            "ec": matrix(ec),
            "el": matrix(el),
            "ej0": matrix(ej0),
        },
        "tolerance": TOLERANCE,
    }


def projection_fixture():
    full = [
        [0.11, 9.0, 8.0, 7.0],
        [6.0, 0.0, 0.22, 5.0],
        [4.0, 0.22, 3.0, 2.0],
        [1.0, 1.0, 1.0, 0.33],
    ]
    structure = [1, 2, 1]
    retained = [0, 1, 3]
    expected = project_retained_diagonal(full, structure, retained)
    return {
        "name": "mixed_scalar_vector_matrix_projection",
        "kind": "projection",
        "structure_index": structure,
        "retain_nodes": retained,
        "matrix": matrix(full),
        "scalar": 0.44,
        "vector": [1.1, 1.2, 1.3],
        "expected": {
            "matrix": matrix(expected),
            "scalar_vector": [0.44] * len(retained),
        },
        "tolerance": TOLERANCE,
    }


def drive_t1_ns(frequency_ghz, inductive_h=0.0, capacitive_f=0.0, impedance_ohm=50.0):
    """Drive-line T1 in ns, derived directly from capacitance and loss rates."""
    ec_2pi_ghz = 2 * math.pi * 0.22
    capacitance_f = E_CHARGE**2 / (2 * ec_2pi_ghz * 1e9 * HBAR)
    omega = 2 * math.pi * frequency_ghz * 1e9
    rates = []
    if inductive_h > 0:
        rates.append(
            omega**4 * inductive_h**2 * capacitance_f / impedance_ohm
        )
    if capacitive_f > 0:
        correction = 1 + (omega * capacitive_f * impedance_ohm) ** 2
        rates.append(
            omega**2 * capacitive_f**2 * impedance_ohm / (capacitance_f * correction)
        )
    return math.inf if not rates else 1e9 / sum(rates)


def drive_fixture(name, couple_type, couple_term, expected_t1_ns):
    return {
        "name": name,
        "kind": "drive_t1",
        "qubit_frequency_ghz": 5.2,
        "ec": [[2 * math.pi * 0.22]],
        "couple_type": couple_type,
        "couple_term": couple_term,
        "expected_t1_ns": expected_t1_ns,
        "tolerance": TOLERANCE,
    }


def build_fixture():
    single = energy_fixture(
        "single_grounded_80fF_1p2nH_1kOhm",
        [1],
        [[80e-15]],
        [[1.2e-9]],
        [[1000.0]],
    )
    mixed = energy_fixture(
        "mixed_grounded_floating_python_shape_fixture",
        [2, 1],
        [
            [1.8, -0.25, -0.1],
            [-0.25, 1.6, -0.15],
            [-0.1, -0.15, 1.4],
        ],
        [
            [40.0, 90.0, 100.0],
            [90.0, 45.0, 95.0],
            [100.0, 95.0, 50.0],
        ],
        [
            [1e20, 11.0, 1e20],
            [11.0, 1e20, 12.0],
            [1e20, 12.0, 13.0],
        ],
    )
    return {
        "schema": "suqu.p1-fixtures.v1",
        "provenance": {
            "imports_qutip_test_stub": False,
            "uses_engine_output_as_reference": False,
            "reference_class": "independent_numpy_scipy",
            "method": "Independent NumPy/SciPy evaluation of documented equations",
            "imports_pysuqu": False,
            "imports_qutip": False,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "python_version": platform.python_version(),
        },
        "physical_constants": {
            "e_charge_C": E_CHARGE,
            "hbar_J_s": HBAR,
            "pi": math.pi,
        },
        "energy_units": ENERGY_UNITS,
        "tolerance": TOLERANCE,
        "compiler_integration": {
            "name": "suquc_mixed_grounded_floating_to_complex_engine",
            "circuit": {
                "structure_index": [2, 1],
                **mixed["input"],
                "flux": [[0.0, 0.17, 0.0], [0.17, 0.0, 0.0], [0.0, 0.0, 0.09]],
                "trunc_ener_level": [2, 2],
                "junc_ratio": [[1.0, 1.15, 0.0], [1.15, 1.0, 0.0], [0.0, 0.0, 1.05]],
            },
            "expected_ec": mixed["expected"]["ec"],
            "expected_eigenvalues": np.linalg.eigvalsh(
                np.asarray(mixed["expected"]["ec"], dtype=float)
            ).tolist(),
            "result_label": "ec_eigenvalues",
            "tolerance": TOLERANCE,
        },
        "cases": [
            single,
            mixed,
            projection_fixture(),
            drive_fixture(
                "capacitive_fractional_drive",
                "capac",
                2.5e-15,
                drive_t1_ns(5.2, capacitive_f=2.5e-15),
            ),
            drive_fixture(
                "inductive_fractional_drive",
                "induc",
                12e-15,
                drive_t1_ns(5.2, inductive_h=12e-15),
            ),
            drive_fixture(
                "inducap_mixed_drive",
                "inducap",
                [12e-15, 2.5e-15],
                drive_t1_ns(5.2, inductive_h=12e-15, capacitive_f=2.5e-15),
            ),
            drive_fixture(
                "capacinduc_mixed_drive_reversed_order",
                "capacinduc",
                [2.5e-15, 12e-15],
                drive_t1_ns(5.2, inductive_h=12e-15, capacitive_f=2.5e-15),
            ),
        ],
    }


def normalized_json(fixture):
    return json.dumps(fixture, indent=2, allow_nan=False, sort_keys=False) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "tests/fixtures/p1_circuit.json")
    parser.add_argument("--check", action="store_true", help="Check reproducibility without writing")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        try:
            checked_in = args.output.read_text(encoding="utf-8")
        except OSError as exc:
            raise SystemExit(f"Cannot read fixture {args.output}: {exc}") from exc
        # Library version metadata is provenance, not numerical content.  A
        # different installed version must not make an otherwise identical
        # fixture irreproducible; numerical and tolerance changes still differ.
        def without_library_versions(document):
            document = dict(document)
            provenance = dict(document["provenance"])
            for key in ("numpy_version", "scipy_version", "python_version"):
                provenance.pop(key, None)
            document["provenance"] = provenance
            return document

        try:
            numerical_fixture = json.loads(checked_in)
            regenerated_fixture = json.loads(generated)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid checked-in fixture JSON: {exc}") from exc
        if without_library_versions(numerical_fixture) != without_library_versions(regenerated_fixture):
            raise SystemExit(
                f"Fixture differs from generated numerical content: {args.output}\n"
                "Run scripts/export_p1_fixtures.py and inspect the numerical diff."
            )
        print(f"Fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independently computed P1 fixtures: {args.output}")


if __name__ == "__main__":
    main()
