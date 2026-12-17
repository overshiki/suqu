#!/usr/bin/env python3
"""Export independent NumPy/SciPy validation fixtures for carrier/frame drives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy
import scipy.linalg
from scipy.integrate import solve_ivp

from export_p3_spectrum_fixtures import spectrum_case

SPEC = {
    "structure_index": [1],
    "capacitance": [[80e-15]],
    "inductance": [[1e20]],
    "resistance": [[10000.0]],
    "flux": [[0.125]],
    "trunc_ener_level": [3],
    "junc_ratio": [[1.2]],
}

ANHARMONICITY = -0.25  # waveform.ml default envelope anharmonicity for DRAG
TOLERANCE = {
    "relative": 1e-4,
    "absolute": 1e-4,
    "rationale": "Independent DOP853 integration with analytic carrier; compiler-program bounds are smaller per-case tolerances for sampling, RWA, and leakage.",
}


def charge_operator(n):
    a = np.zeros((n, n), dtype=complex)
    for index in range(1, n):
        a[index - 1, index] = np.sqrt(index)
    return -0.5j * (a - a.conj().T)


def number_operator(n):
    return np.diag(np.arange(n, dtype=float))


def waveform(t, drive):
    duration = float(drive["duration"])
    amplitude = float(drive.get("peak_amp", 1.0))
    shape = drive.get("shape", "cosine")
    drag = float(drive.get("drag_coeff", 0.0))
    if shape == "cosine":
        base = amplitude * 0.5 * (1.0 - np.cos(2.0 * np.pi * t / duration))
        derivative = amplitude * 0.5 * (2.0 * np.pi / duration) * np.sin(2.0 * np.pi * t / duration)
    elif shape == "square":
        base = amplitude + 0.0 * t
        derivative = 0.0 * t
    else:
        raise ValueError(f"unsupported fixture shape {shape}")
    quadrature = drag * derivative / ANHARMONICITY if drag != 0.0 and shape != "square" else 0.0 * t
    return base, quadrature


def lab_coefficient(t, drive):
    base, quadrature = waveform(t, drive)
    theta = 2.0 * np.pi * float(drive["carrier_ghz"]) * t + float(drive.get("phase", 0.0))
    return base * np.cos(theta) - quadrature * np.sin(theta)


def reference_model():
    case = spectrum_case("p87_grounded_transmon", SPEC)
    hamiltonian = np.array(
        [[complex(v["re"], v["im"]) if isinstance(v, dict) else complex(v) for v in row]
         for row in case["hamiltonian"]],
        dtype=complex,
    )
    eigenvalues, eigenvectors = scipy.linalg.eigh(hamiltonian)
    n = int(hamiltonian.shape[0])
    charge = charge_operator(n)
    number = number_operator(n)
    charge_rot = eigenvectors.conj().T @ charge @ eigenvectors
    band_plus = np.triu(charge_rot, 1)
    band_minus = band_plus.conj().T
    quadrature_x = band_plus + band_minus
    quadrature_y = 1j * (band_minus - band_plus)
    return {
        "hamiltonian": hamiltonian,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "charge": charge,
        "number": number,
        "charge_rot": charge_rot,
        "quadrature_x": quadrature_x,
        "quadrature_y": quadrature_y,
        "f01_ghz": float((eigenvalues[1] - eigenvalues[0]) / (2.0 * np.pi)),
    }


def exact_lab(model, drive):
    duration = float(drive["duration"])
    hamiltonian = model["hamiltonian"]
    charge = model["charge"]
    ground = model["eigenvectors"][:, 0].astype(complex)
    ground = ground / np.linalg.norm(ground)

    def rhs(t, state):
        coefficient = lab_coefficient(t, drive)
        return -1j * (hamiltonian + coefficient * charge) @ state

    solution = solve_ivp(
        rhs, (0.0, duration), ground, method="DOP853", rtol=1e-12, atol=1e-14
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    final = solution.y[:, -1]
    eigenbasis = model["eigenvectors"].conj().T @ final
    observable = float(np.real(final.conj() @ model["number"] @ final))
    return {
        "final_observable": observable,
        "eigen_populations": [float(abs(v) ** 2) for v in eigenbasis],
    }


def independent_rotating(model, drive):
    duration = float(drive["duration"])
    levels = len(model["eigenvalues"])
    frequency = 2.0 * np.pi * float(drive["carrier_ghz"])
    static_rot = np.diag(model["eigenvalues"] - frequency * np.arange(levels))
    quadrature_x = model["quadrature_x"]
    quadrature_y = model["quadrature_y"]
    observable_rot = model["eigenvectors"].conj().T @ model["number"] @ model["eigenvectors"]
    phase = float(drive.get("phase", 0.0))
    cos_phi = np.cos(phase)
    sin_phi = np.sin(phase)

    def rhs(t, state):
        base, quadrature = waveform(t, drive)
        in_phase = base * cos_phi - quadrature * sin_phi
        rotation_quadrature = base * sin_phi + quadrature * cos_phi
        x_coefficient = 0.5 * in_phase
        y_coefficient = -0.5 * rotation_quadrature
        operator = static_rot + x_coefficient * quadrature_x + y_coefficient * quadrature_y
        return -1j * operator @ state

    initial = np.zeros(levels, dtype=complex)
    initial[0] = 1.0
    solution = solve_ivp(
        rhs, (0.0, duration), initial, method="DOP853", rtol=1e-12, atol=1e-14
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    final = solution.y[:, -1]
    observable = float(np.real(final.conj() @ observable_rot @ final))
    return {
        "final_observable": observable,
        "populations": [float(abs(v) ** 2) for v in final],
    }


def envelope_integral(drive):
    duration = float(drive["duration"])
    shape = drive.get("shape", "cosine")
    factor = 0.5 if shape == "cosine" else 1.0
    return duration * factor


def sample_density(drive):
    frequency = float(drive["carrier_ghz"])
    sample_dt = float(drive["sample_dt"])
    if frequency <= 0.0:
        return None
    return 1.0 / (frequency * sample_dt)


def build_cases(model):
    f01 = model["f01_ghz"]
    abs_x01 = float(abs(model["charge_rot"][0, 1]))
    abs_x12 = float(abs(model["charge_rot"][1, 2]))
    drives = [
        {
            "name": "lab_resonant_cosine",
            "description": "Sampled lab-frame program at the documented minimum sample density versus exact analytic-carrier integration.",
            "drive": {
                "duration": 2.0,
                "sample_dt": 0.01,
                "shape": "cosine",
                "peak_amp": 1.0,
                "drag_coeff": 0.0,
                "carrier_ghz": f01,
                "phase": 0.0,
                "frame": "lab",
            },
        },
        {
            "name": "lab_detuned_phase_drag",
            "description": "Sampled lab-frame detuned, phase-shifted drive with complex DRAG envelope versus exact analytic-carrier integration.",
            "drive": {
                "duration": 2.0,
                "sample_dt": 0.01,
                "shape": "cosine",
                "peak_amp": 0.8,
                "drag_coeff": 0.4,
                "carrier_ghz": f01 + 0.05,
                "phase": 0.8,
                "frame": "lab",
            },
        },
        {
            "name": "rotating_resonant_phase",
            "description": "Compiler rotating-frame RWA program with a virtual-Z phase versus independent rotating-frame integration, ideal two-level RWA, leakage, and exact lab ground truth.",
            "drive": {
                "duration": 2.0,
                "sample_dt": 0.01,
                "shape": "cosine",
                "peak_amp": 1.0,
                "drag_coeff": 0.0,
                "carrier_ghz": f01,
                "phase": 0.4,
                "frame": "rotating",
            },
        },
        {
            "name": "rotating_detuned_phase_drag",
            "description": "Compiler rotating-frame detuned, phase-shifted DRAG program versus independent rotating-frame integration and exact lab ground truth.",
            "drive": {
                "duration": 2.0,
                "sample_dt": 0.01,
                "shape": "cosine",
                "peak_amp": 0.8,
                "drag_coeff": 0.4,
                "carrier_ghz": f01 + 0.05,
                "phase": -0.3,
                "frame": "rotating",
            },
        },
    ]
    cases = []
    omega = 2.0 * np.pi * f01
    for item in drives:
        drive = item["drive"]
        lab = exact_lab(model, drive)
        rotating = independent_rotating(model, drive)
        frame = drive["frame"]
        amplitude = float(drive["peak_amp"])
        coupling_half = 0.5 * amplitude * abs_x01
        carrier_frequency = 2.0 * np.pi * float(drive["carrier_ghz"])
        non_rwa_bound = 0.05 * coupling_half / carrier_frequency
        expected = {
            "f01_ghz": f01,
            "abs_x01": abs_x01,
            "abs_x12": abs_x12,
            "exact_lab_observable": lab["final_observable"],
            "exact_lab_eigen_populations": lab["eigen_populations"],
            "rotating_independent_observable": rotating["final_observable"],
            "rotating_independent_populations": rotating["populations"],
            "rwa_coupling_half": coupling_half,
            "rwa_theta": coupling_half * envelope_integral(drive),
            "rwa_excited_probability": float(
                np.sin(coupling_half * envelope_integral(drive)) ** 2
            ),
            "non_rwa_bound": non_rwa_bound,
            "leakage_bound": 1e-2,
        }
        density = sample_density(drive)
        if frame == "lab" and density is not None:
            delta = 1.0 - (np.sin(np.pi / density) / (np.pi / density)) ** 2
            expected["samples_per_period"] = float(density)
            expected["interpolation_amplitude_error"] = float(delta)
            expected["lab_observable_bound"] = float(
                3.0 * delta * max(abs(lab["final_observable"]), 0.01)
            )
            expected["lab_population_bound"] = float(
                3.0 * delta * max(lab["eigen_populations"][1], 0.01)
            )
        else:
            expected["rotating_independent_tolerance"] = 1e-4
            expected["rotating_population_tolerance"] = 1e-4
        cases.append(
            {
                "name": item["name"],
                "description": item["description"],
                "drive": drive,
                "tolerance": TOLERANCE,
                "expected": expected,
            }
        )
    return cases


def rejections():
    f01 = 4.76
    base = {
        "duration": 2.0,
        "sample_dt": 0.01,
        "shape": "cosine",
        "peak_amp": 1.0,
        "carrier_ghz": f01,
        "phase": 0.0,
        "frame": "lab",
    }
    return [
        {
            "name": "negative_carrier",
            "drive": {**base, "carrier_ghz": -1.0},
            "error_contains": "nonnegative",
        },
        {
            "name": "unknown_frame",
            "drive": {**base, "frame": "fourier"},
            "error_contains": "must be",
        },
        {
            "name": "coarse_lab_samples",
            "drive": {**base, "sample_dt": 0.2},
            "error_contains": "samples per period",
        },
        {
            "name": "rotating_without_carrier",
            "drive": {**base, "carrier_ghz": 0.0, "frame": "rotating"},
            "error_contains": "requires a positive carrier_ghz",
        },
        {
            "name": "rotating_gate_with_drag",
            "drive": {**base, "drag_coeff": 0.4, "frame": "rotating"},
            "gate": {
                "f01_ghz": f01,
                "target_unitary": [[0, 1], [1, 0]],
                "basis": [[1, 0, 0], [0, 1, 0]],
            },
            "error_contains": "requires a real envelope",
        },
    ]


def build_fixture():
    model = reference_model()
    return {
        "schema": "suqu.p87-carrier-validation-fixtures.v1",
        "provenance": {
            "reference_class": "independent_numpy_scipy",
            "method": "Independent NumPy Hamiltonian assembly and scipy.linalg.eigh; scipy.integrate.solve_ivp DOP853 with analytic carrier waveforms as ground truth.",
            "imports_pysuqu": False,
            "imports_qutip": False,
            "imports_qutip_test_stub": False,
            "uses_engine_output_as_reference": False,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "python_version": platform.python_version(),
        },
        "circuit": SPEC,
        "eigenvectors": [[float(z.real) for z in row] for row in model["eigenvectors"]],
        "tolerance": TOLERANCE,
        "cases": build_cases(model),
        "rejections": rejections(),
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
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "tests/fixtures/p87_carrier_validation.json",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = normalized_json(build_fixture())
    if args.check:
        checked_in = json.loads(args.output.read_text(encoding="utf-8"))
        if numerical_content(checked_in) != numerical_content(json.loads(generated)):
            raise SystemExit(
                f"Fixture differs from generated numerical content: {args.output}"
            )
        print(f"P87 carrier fixture is reproducible: {args.output}")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Wrote independent P87 carrier validation fixtures: {args.output}")


if __name__ == "__main__":
    main()
