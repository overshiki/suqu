#!/usr/bin/env python3
"""Independent reference values for the three noise-decoherence models.

Reimplements the core rate formulas (Z white-noise dephasing Tphi1, XY
inductive/capacitive T1, R readout-cavity Tphi) directly from their documented
equations and cross-checks them against pysuqu's analyzers in development.
The fixture itself is computed from the equations only (no pysuqu import at
export time, no QuTiP).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy


H = 6.62607015e-34
HBAR = 1.0545718176461565e-34
KB = 1.380649e-23
E = 1.602176634e-19
PHI0 = HBAR * np.pi / E


def temp2nbar(T, f):
    return 1.0 / (np.exp(HBAR * 2 * np.pi * f / (T * KB)) - 1.0)


def t2sii_double(T, f, R=50.0):
    if T == 0:
        return 0.0
    return H * f / R * (1 / np.tanh(H * f / (2 * KB * T)) + 1) / 4


def sii_d2s(S, f, R=50.0):
    return 2 * S - H * f / (2 * R)


def z_tphi1(white_noise, white_ref_freq, sensitivity, couple_term):
    sw = sii_d2s(white_noise, white_ref_freq) * (2 * sensitivity * couple_term) ** 2
    return 4 / sw if sw > 0 else np.inf


def xy_inductive_gamma(S, L, Ej, Ec):
    coupling = 2e9 * np.pi * L * Ej * (2 * Ec / Ej) ** 0.25 / PHI0
    return S * coupling ** 2


def xy_capacitive_gamma(S, C, Ej, Ec, Z):
    voltage_psd = S * Z ** 2
    coupling = 2e9 * np.pi * C * (8 * Ej * Ec ** 3) ** 0.25 / E
    return voltage_psd * coupling ** 2


def xy_t1(T, qubit_freq, Ej, Ec, couple_term, couple_type, Z=50.0):
    s_pos = t2sii_double(T, qubit_freq)
    s_neg = t2sii_double(T, -qubit_freq)
    inductive = couple_term if couple_type == "induc" else 0.0
    capacitive = couple_term if couple_type == "capac" else 0.0
    g_up = (xy_inductive_gamma(s_neg, inductive, Ej, Ec) if inductive > 0 else 0.0) + (
        xy_capacitive_gamma(s_neg, capacitive, Ej, Ec, Z) if capacitive > 0 else 0.0)
    g_down = (xy_inductive_gamma(s_pos, inductive, Ej, Ec) if inductive > 0 else 0.0) + (
        xy_capacitive_gamma(s_pos, capacitive, Ej, Ec, Z) if capacitive > 0 else 0.0)
    t1_noise = 1 / (g_up + g_down) if (g_up + g_down) > 0 else np.inf
    return {"gamma_up": g_up, "gamma_down_noise": g_down, "t1_noise": t1_noise}


def r_tphi(nbar, kappa, chi):
    eta = kappa ** 2 / (kappa ** 2 + 4 * chi ** 2)
    nbar_th = nbar * eta
    gamma_phi = nbar_th * (nbar_th + 1) * 4 * chi ** 2 / kappa
    return 1 / gamma_phi if gamma_phi > 1e-15 else np.inf


def build_fixture():
    return {
        "schema": "suqu.p6-noise-decoherence-fixtures.v1",
        "provenance": {
            "imports_qutip_test_stub": False,
            "reference_class": "independent_numpy_scipy",
            "method": "Direct evaluation of documented Z/XY/R noise-decoherence rate formulas; "
                      "spot-checked against pysuqu analyzers in development",
            "imports_pysuqu": False,
            "imports_qutip": False,
            "uses_engine_output_as_reference": False,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "python_version": platform.python_version(),
        },
        "constants": {"Phi0": PHI0},
        "z": {
            "case": {"white_noise": 1e-20, "white_ref_freq": 5e9, "sensitivity": 1e9, "couple_term": 1e-12},
            "expected_tphi1": z_tphi1(1e-20, 5e9, 1e9, 1e-12),
        },
        "helpers": {
            "nbar": {"temperature": 0.05, "freq": 6.5e9, "expected": temp2nbar(0.05, 6.5e9)},
            "t2sii": {"temperature": 0.1, "freq": 5e9, "resistance": 50.0,
                      "expected": t2sii_double(0.1, 5e9, 50.0)},
            "sii_d2s": {"double_sided": 1e-20, "freq": 5e9, "resistance": 50.0,
                        "expected": sii_d2s(1e-20, 5e9, 50.0)},
        },
        "xy": {
            "case": {"white_noise_temperature": 0.05, "qubit_freq": 5e9, "ej": 15e9, "ec": 0.2e9,
                     "couple_term": 2e-15, "couple_type": "induc", "line_impedance": 50.0},
            "expected": xy_t1(0.05, 5e9, 15e9, 0.2e9, 2e-15, "induc", 50.0),
        },
        "r": {
            "case": {"nbar": 0.1, "kappa": 6e6, "chi": 1e6},
            "expected_tphi": r_tphi(0.1, 6e6, 1e6),
        },
        "tolerance": {"relative": 1e-9, "absolute": 1e-30},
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
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "tests/fixtures/p6_noise_decoherence.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        if numerical_content(checked_in) != numerical_content(json.loads(generated)):
            raise SystemExit(f"Fixture differs from generated numerical content: {args.output}")
        print(f"Noise-decoherence fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent noise-decoherence fixtures: {args.output}")


if __name__ == "__main__":
    main()
