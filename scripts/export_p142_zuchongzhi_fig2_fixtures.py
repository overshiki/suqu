#!/usr/bin/env python3
"""Export independent P142 Zuchongzhi Fig. 2 fixtures.

The two reference points (panel a f-LRU starting in |f,0>, panel b e-RST
starting in |e,0>) are integrated from first principles with NumPy/SciPy
using the flux-modulated transmon model in the ordered qutrit x resonator
basis.  Calibration dictionaries, resonance extraction cases and the ac-Stark
quadratic fit are computed independently inside this exporter; no compiler or
engine output is used as a golden value.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fixture_provenance import trusted_provenance  # noqa: E402
import export_p138_flux_modulated_reset_fixtures as p138  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "p142_zuchongzhi_fig2.json"
TWO_PI = 2.0 * np.pi

PROFILE = {
    "qubit": "Q01",
    "transmon": {
        "ec_ghz": 0.25,
        "ej0_ghz": 15.0,
        "f01_ghz": 4.2,
        "anharmonicity_ghz": -0.21,
    },
    "resonator": {
        "frequency_ghz": 6.5,
        "kappa_per_ns": 0.05,
        "coupling_ghz": 0.02,
        "levels": 2,
    },
    "pi": {
        "shape": "cosine",
        "duration_ns": 20.0,
        "peak_amp": 0.06,
        "drag_coeff": 0.0,
    },
    "pi_half": {
        "shape": "cosine",
        "duration_ns": 20.0,
        "peak_amp": 0.03,
        "drag_coeff": 0.0,
    },
    "f_lru": {
        "frequency_ghz": 1.82,
        "effective_coupling_ghz": 0.03,
        "duration_ns": 0.5,
        "padding_ns": 0.05,
        "shape": "table",
        "points": [[0.0, 1.0], [0.4, 1.0]],
    },
    "e_rst": {
        "frequency_ghz": 1.57,
        "effective_coupling_ghz": 0.03,
        "duration_ns": 0.5,
        "padding_ns": 0.05,
        "shape": "table",
        "points": [[0.0, 1.0], [0.4, 1.0]],
    },
    "flux_bias_phi0": 0.1,
    "panel_a": {
        "coarse_frequencies_ghz": {"start": 1.5, "stop": 1.7, "count": 3},
        "coarse_amplitudes_phi0": {"start": 0.08, "stop": 0.12, "count": 3},
        "fine_amplitudes_phi0": {"start": 0.08, "stop": 0.12, "count": 3},
    },
    "panel_b": {
        "coarse_frequencies_ghz": {"start": 1.45, "stop": 1.65, "count": 3},
        "coarse_amplitudes_phi0": {"start": 0.08, "stop": 0.12, "count": 3},
        "fine_amplitudes_phi0": {"start": 0.08, "stop": 0.12, "count": 3},
    },
}

PANEL_A_POINT = {"panel": "f_lru", "frequency_ghz": 1.6, "modulation_amplitude_phi0": 0.09}
PANEL_B_POINT = {"panel": "e_rst", "frequency_ghz": 1.5, "modulation_amplitude_phi0": 0.09}


def descriptor_with_frequency(sideband: dict, frequency_ghz: float) -> dict:
    descriptor = {
        "frequency_ghz": float(frequency_ghz),
        "effective_coupling_ghz": float(sideband["effective_coupling_ghz"]),
        "duration_ns": float(sideband["duration_ns"]),
        "padding_ns": float(sideband["padding_ns"]),
        "shape": sideband["shape"],
    }
    if sideband["shape"] == "table":
        descriptor["points"] = [[float(t), float(v)] for t, v in sideband["points"]]
    else:
        descriptor["rise_ns"] = float(sideband["rise_ns"])
    return descriptor


def envelope_json(envelope: dict) -> dict:
    result = {
        "shape": envelope["shape"],
        "duration_ns": float(envelope["duration_ns"]),
        "peak_amp": float(envelope["peak_amp"]),
    }
    result["drag_coeff"] = float(envelope.get("drag_coeff", 0.0))
    if envelope.get("sigma") is not None:
        result["sigma"] = float(envelope["sigma"])
    if envelope.get("rise_ns") is not None:
        result["rise_ns"] = float(envelope["rise_ns"])
    return result


def calibration_from_profile(
    profile: dict, panel: str, frequency_ghz: float, modulation_amplitude_phi0: float
) -> dict:
    f_lru = descriptor_with_frequency(
        profile["f_lru"],
        frequency_ghz if panel == "f_lru" else profile["f_lru"]["frequency_ghz"],
    )
    e_rst = descriptor_with_frequency(
        profile["e_rst"],
        frequency_ghz if panel == "e_rst" else profile["e_rst"]["frequency_ghz"],
    )
    qubit = profile["qubit"]
    return {
        "frame": "rotating",
        "qubits": {
            qubit: {
                "mode": 0,
                "f01_ghz": float(profile["transmon"]["f01_ghz"]),
                "anharmonicity_ghz": float(profile["transmon"]["anharmonicity_ghz"]),
                "pi": envelope_json(profile["pi"]),
                "pi_half": envelope_json(profile["pi_half"]),
                "resonator": {
                    "frequency_ghz": float(profile["resonator"]["frequency_ghz"]),
                    "kappa_per_ns": float(profile["resonator"]["kappa_per_ns"]),
                    "coupling_ghz": float(profile["resonator"]["coupling_ghz"]),
                    "levels": int(profile["resonator"]["levels"]),
                },
                "lru": copy.deepcopy(f_lru),
                "rst": {"f_lru": copy.deepcopy(f_lru), "e_rst": copy.deepcopy(e_rst)},
                "flux_modulation": {
                    "ec_ghz": float(profile["transmon"]["ec_ghz"]),
                    "ej0_ghz": float(profile["transmon"]["ej0_ghz"]),
                    "flux_bias_phi0": float(profile["flux_bias_phi0"]),
                    "modulation_amplitude_phi0": float(modulation_amplitude_phi0),
                },
            }
        },
    }


def integrate_density_with_initial(
    static_local: np.ndarray,
    flux_operators: list[np.ndarray],
    collapse: np.ndarray,
    drive_samples: np.ndarray,
    time_points: np.ndarray,
    initial_index: int,
) -> np.ndarray:
    dim = static_local.shape[0]
    initial = np.zeros(dim, dtype=complex)
    initial[initial_index] = 1.0
    rho0_vec = np.outer(initial, initial.conj()).reshape(-1)

    def hamiltonian_at(time: float) -> np.ndarray:
        h = static_local.astype(complex).copy()
        for k in range(drive_samples.shape[0]):
            coeff = float(np.interp(time, time_points, drive_samples[k]))
            if coeff != 0.0:
                h = h + coeff * flux_operators[k]
        return h

    l_dag_l = collapse.conj().T @ collapse

    def rhs(_time: float, y: np.ndarray) -> np.ndarray:
        rho = y.reshape(dim, dim)
        h = hamiltonian_at(_time)
        drho = -1j * (h @ rho - rho @ h)
        drho += collapse @ rho @ collapse.conj().T - 0.5 * (
            l_dag_l @ rho + rho @ l_dag_l
        )
        return drho.reshape(-1)

    solution = solve_ivp(
        rhs,
        (float(time_points[0]), float(time_points[-1])),
        rho0_vec,
        method="DOP853",
        t_eval=time_points,
        rtol=1.0e-10,
        atol=1.0e-12,
        max_step=0.0025,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    final = solution.y[:, -1].reshape(dim, dim)
    return 0.5 * (final + final.conj().T)


def independent_populations(density: np.ndarray, levels: int) -> dict[str, float]:
    return {
        "p_g": float(sum(density[0 * levels + r, 0 * levels + r].real for r in range(levels))),
        "p_e": float(sum(density[1 * levels + r, 1 * levels + r].real for r in range(levels))),
        "p_f": float(sum(density[2 * levels + r, 2 * levels + r].real for r in range(levels))),
    }


def reference_point(panel: str, point: dict) -> dict:
    calibration = calibration_from_profile(
        PROFILE, panel, point["frequency_ghz"], point["modulation_amplitude_phi0"]
    )
    qubit = calibration["qubits"][PROFILE["qubit"]]
    model = p138.transmon_model(qubit)
    levels = int(qubit["resonator"]["levels"])
    initial_level = 2 if panel == "f_lru" else 1
    initial_index = initial_level * levels
    pulse_kind = "f_lru" if panel == "f_lru" else "e_rst"
    pulse = p138.pulse_sideband(qubit, pulse_kind)
    time_points = p138.build_time_points([(pulse, 0.0)], 0.05)
    drive_samples, phi_values = p138.flux_samples(
        model, qubit, [(pulse_kind, 0.0)], time_points
    )
    density = integrate_density_with_initial(
        model["static_local"],
        model["flux_operators"],
        model["collapse"],
        drive_samples,
        time_points,
        initial_index,
    )
    populations = independent_populations(density, levels)
    signal = populations["p_f"] if panel == "f_lru" else populations["p_e"]
    return {
        "point": {
            **point,
            "panel": panel,
            "pulse": "LRU" if panel == "f_lru" else "ERST",
            "qcis": f"{'LRU' if panel == 'f_lru' else 'ERST'} {PROFILE['qubit']}\n",
        },
        "calibration": calibration,
        "levels": levels,
        "dimension": 3 * levels,
        "initial_level": initial_level,
        "initial_index": initial_index,
        "initial_e0_index": levels,
        "initial_g0_index": 0,
        "time_points": [float(value) for value in time_points],
        "phi_min_phi0": float(min(phi_values)),
        "phi_max_phi0": float(max(phi_values)),
        "final_density": p138.complex_list(density),
        "populations": populations,
        "signal": float(signal),
    }


def resonance_cases() -> list[dict]:
    cases = [
        {
            "name": "interior_minimum",
            "frequencies_ghz": [1.0, 1.1, 1.2, 1.3, 1.4],
            "signals": [0.9, 0.5, 0.2, 0.6, 0.9],
            "tie_tol": 1.0e-12,
        },
        {
            "name": "left_edge_minimum",
            "frequencies_ghz": [1.0, 1.1, 1.2, 1.3],
            "signals": [0.1, 0.3, 0.5, 0.8],
            "tie_tol": 1.0e-12,
        },
        {
            "name": "tied_minimum_lowest_index",
            "frequencies_ghz": [1.0, 1.1, 1.2, 1.3, 1.4],
            "signals": [0.5, 0.2, 0.6, 0.2, 0.5],
            "tie_tol": 1.0e-12,
        },
    ]
    output = []
    for case in cases:
        frequencies = case["frequencies_ghz"]
        signals = case["signals"]
        minimum = min(signals)
        tied = tuple(
            index
            for index, value in enumerate(signals)
            if abs(value - minimum) <= case["tie_tol"]
        )
        index = tied[0]
        output.append(
            {
                **case,
                "expected": {
                    "frequency_ghz": float(frequencies[index]),
                    "index": index,
                    "min_signal": float(minimum),
                    "out_of_window": index == 0 or index == len(signals) - 1,
                    "ambiguous": len(tied) > 1,
                    "tied_indices": list(tied),
                },
            }
        )
    return output


def fit_case() -> dict:
    amplitudes = [0.05, 0.075, 0.1, 0.125]
    frequencies = [4.18, 4.155, 4.12, 4.075]
    x = np.asarray(amplitudes, dtype=float)
    y = np.asarray(frequencies, dtype=float)
    design = np.column_stack((np.ones_like(x), x * x))
    coeffs, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    omega0 = float(coeffs[0])
    c = float(coeffs[1])
    fitted = omega0 + c * x * x
    residuals = y - fitted
    return {
        "amplitudes_phi0": amplitudes,
        "resonance_frequencies_ghz": frequencies,
        "expected": {
            "omega0_ghz": omega0,
            "c_ghz_per_phi0_sq": c,
            "fitted_frequencies_ghz": [float(value) for value in fitted],
            "residuals_ghz": [float(value) for value in residuals],
            "rms_residual_ghz": float(np.sqrt(np.mean(residuals * residuals))),
        },
    }


def build() -> dict:
    panel_a = reference_point("f_lru", PANEL_A_POINT)
    panel_b = reference_point("e_rst", PANEL_B_POINT)
    return {
        "schema": "suqu.p142_zuchongzhi_fig2.v1",
        "provenance": trusted_provenance(
            "Independent NumPy/SciPy flux-modulated transmon workspace "
            "projection and Lindblad density integration for two Fig. 2 "
            "basis-state points, plus independent resonance and least-squares "
            "ac-Stark reference calculations."
        ),
        "tolerance": 2.0e-5,
        "profile": PROFILE,
        "panel_a_reference": panel_a,
        "panel_b_reference": panel_b,
        "resonance_cases": resonance_cases(),
        "fit_case": fit_case(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=FIXTURE)
    args = parser.parse_args()
    payload = build()
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.check:
        existing = args.output.read_text(encoding="utf-8")
        if existing != text:
            raise SystemExit(
                f"{args.output} is not reproducible from {Path(__file__).name}"
            )
        print(f"checked {args.output}")
    else:
        args.output.write_text(text, encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
