#!/usr/bin/env python3
"""Independent reference values for readout-frequency coupling.

Reimplements the documented readout-coupling formulas directly; cross-checked
against pysuqu's GroundedTransmon/FloatingTransmon.get_readout_couple in
development. The fixture is computed from the equations only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy


HBAR = 1.0545718176461565e-34
E = 1.602176634e-19
RLINE = 50.0


def transmon_capacitance(ec_2pi_ghz):
    return E ** 2 / (2 * ec_2pi_ghz * 1e9 * HBAR)


def resonator_capacitance(readout_freq):
    return 1 / (8 * readout_freq * RLINE)


def grounded_readout_coupling(qubit_freq_ghz, readout_freq, ec_2pi_ghz, cqr):
    omega_q = qubit_freq_ghz * 1e9 * 2 * np.pi
    omega_r = readout_freq * 2 * np.pi
    cq = transmon_capacitance(ec_2pi_ghz)
    cr = resonator_capacitance(readout_freq)
    return cqr * np.sqrt(omega_r * omega_q / (cr * cq)) / 2


def floating_readout_coupling(qubit_freq_ghz, readout_freq, ec_2pi_ghz,
                              maxwell_i, maxwell_j, c_ij, c_ji, qrcouple):
    omega_q = qubit_freq_ghz * 1e9 * 2 * np.pi
    omega_r = readout_freq * 2 * np.pi
    cq = transmon_capacitance(ec_2pi_ghz)
    cr = resonator_capacitance(readout_freq)
    cqr1, cqr2 = qrcouple
    cq1 = maxwell_i - c_ij - cqr1
    cq2 = maxwell_j - c_ji - cqr2
    c_eff = abs(cqr1 * cq1 - cqr2 * cq2) / (cq1 + cq2)
    return c_eff * np.sqrt(omega_r * omega_q / (cr * cq)) / 2


def build_fixture():
    grounded = grounded_readout_coupling(4.762644473742975, 6.5e9, 1.521334253617467, 5e-15)
    floating = floating_readout_coupling(4.95078646148053, 6.5e9, 1.8298838111329738,
                                         1.18e-13, 1.33e-13, 8e-15, 8e-15, (1e-14, 2e-15))
    return {
        "schema": "suqu.p6-readout-coupling-fixtures.v1",
        "provenance": {
            "imports_qutip_test_stub": False,
            "reference_class": "independent_numpy_scipy",
            "method": "Direct evaluation of documented readout-coupling formulas; "
                      "cross-checked against pysuqu get_readout_couple",
            "imports_pysuqu": False,
            "imports_qutip": False,
            "uses_engine_output_as_reference": False,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "python_version": platform.python_version(),
        },
        "constants": {"RLINE": RLINE},
        "grounded": {
            "case": {"qubit_freq": 4.762644473742975, "readout_freq": 6.5e9,
                     "ec_2pi_ghz": 1.521334253617467, "couple_capacitance": 5e-15},
            "expected_g": float(grounded),
            "expected_mhz": float(grounded / 1e6 / 2 / np.pi),
        },
        "floating": {
            "case": {"qubit_freq": 4.95078646148053, "readout_freq": 6.5e9,
                     "ec_2pi_ghz": 1.8298838111329738, "maxwell_capac_i": 1.18e-13,
                     "maxwell_capac_j": 1.33e-13, "c_ij": 8e-15, "c_ji": 8e-15,
                     "qrcouple": [1e-14, 2e-15]},
            "expected_g": float(floating),
            "expected_mhz": float(floating / 1e6 / 2 / np.pi),
        },
        "tolerance": {"relative": 1e-9, "absolute": 1e-30},
    }


def normalized_json(fixture):
    return json.dumps(fixture, indent=2, allow_nan=False) + "\n"


def numerical_content(document):
    document = dict(document)
    prov = dict(document["provenance"])
    for key in ("numpy_version", "scipy_version", "python_version"):
        prov.pop(key, None)
    document["provenance"] = prov
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "tests/fixtures/p6_readout_coupling.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        if numerical_content(checked_in) != numerical_content(json.loads(generated)):
            raise SystemExit(f"Fixture differs from generated numerical content: {args.output}")
        print(f"Readout-coupling fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent readout-coupling fixtures: {args.output}")


if __name__ == "__main__":
    main()
