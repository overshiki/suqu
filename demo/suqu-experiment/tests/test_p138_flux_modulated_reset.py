"""P138: optional full flux-modulated transmon-resonator LRU/RST model."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

import suqu_experiment as sx
from suqu_experiment.circuit import CircuitError
from suqu_experiment.qcis import build_calibration, run_qcis

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "p138_flux_modulated_reset.json"
)


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text())


def _density(value: list[list[dict]]) -> np.ndarray:
    return np.asarray(
        [[complex(cell["re"], cell["im"]) for cell in row] for row in value],
        dtype=complex,
    )


def test_flux_modulated_density_matches_independent_lindblad_reference() -> None:
    fixture = _fixture()
    model = fixture["flux_model"]
    result = run_qcis(
        fixture["program"],
        calibration=fixture["calibration"],
    )

    expected = _density(model["expected_final_density"])
    assert result.final_density.shape == expected.shape
    np.testing.assert_allclose(
        result.final_density,
        expected,
        atol=float(fixture["tolerance"]),
        rtol=0.0,
    )
    np.testing.assert_allclose(
        result.final_density,
        result.final_density.conj().T,
        atol=1.0e-10,
    )
    assert np.trace(result.final_density) == pytest.approx(1.0, abs=1.0e-10)
    assert len(result.densities) == len(model["time_points"])
    for label, expected_prob in model["expected_measurements"].items():
        assert result.measurements[label] == pytest.approx(
            expected_prob, abs=float(fixture["tolerance"])
        )


def test_default_rwa_model_is_unchanged_without_flux_metadata() -> None:
    fixture = _fixture()
    result = run_qcis(
        fixture["program"],
        calibration=fixture["default_calibration"],
    )

    assert result.final_density.shape == (6, 6)
    assert np.trace(result.final_density) == pytest.approx(1.0, abs=1.0e-10)
    assert set(result.measurements) == {"measurement_Q01_0", "measurement_Q01_1"}
    assert sum(result.measurements.values()) == pytest.approx(1.0, abs=1.0e-10)
    assert result.measurements["measurement_Q01_0"] == pytest.approx(
        1.0, abs=1.0e-2
    )


@pytest.mark.parametrize(
    "rejection",
    _fixture()["rejections"],
    ids=lambda case: case["name"],
)
def test_rejections(rejection: dict) -> None:
    fixture = _fixture()
    calibration = copy.deepcopy(
        fixture["rejection_calibrations"][rejection["calibration"]]
    )
    with pytest.raises(CircuitError) as info:
        run_qcis(rejection["program"], calibration=calibration)
    message = str(info.value)
    for needle in rejection["error_contains"]:
        assert needle.lower() in message.lower(), message


def test_build_calibration_attaches_flux_modulation():
    device = sx.Transmon(
        ec=sx.Frequency(0.22), ej=sx.Frequency(15.0), el=sx.Frequency(1e-6), levels=3
    )
    _calibration = build_calibration(
        device,
        resonators={
            "Q01": {
                "levels": 2,
                "frequency_ghz": 6.5,
                "kappa_per_ns": 0.05,
                "coupling_ghz": 0.02,
            }
        },
        flux_modulations={
            "Q01": {
                "ec_ghz": 0.22,
                "ej0_ghz": 15.0,
                "flux_bias_phi0": 0.1,
                "modulation_amplitude_phi0": 0.05,
            }
        },
    )
    assert _calibration["qubits"]["Q01"]["flux_modulation"] == {
        "ec_ghz": 0.22,
        "ej0_ghz": 15.0,
        "flux_bias_phi0": 0.1,
        "modulation_amplitude_phi0": 0.05,
    }
    with pytest.raises(ValueError, match="unknown qubit"):
        build_calibration(
            device,
            flux_modulations={
                "Q02": {
                    "ec_ghz": 0.22,
                    "ej0_ghz": 15.0,
                    "flux_bias_phi0": 0.1,
                    "modulation_amplitude_phi0": 0.05,
                }
            },
        )
