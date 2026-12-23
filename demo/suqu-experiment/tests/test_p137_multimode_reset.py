"""P137: multi-qubit/multi-mode LRU/RST lowering and explicit truncation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from suqu_experiment.qcis import (
    _density_terminal_measurements,
    run_qcis,
)
from suqu_experiment.circuit import CircuitError

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "p137_multimode_reset.json"
)


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text())


def test_terminal_multi_qubit_born_probabilities_from_product_density() -> None:
    fixture = _fixture()
    calibration = fixture["calibration"]
    case = fixture["decode_case"]
    diagonal = np.asarray(case["diagonal"], dtype=float)
    density = np.diag(diagonal).astype(complex)
    densities = density.reshape(1, 36, 36)

    measurements, traces = _density_terminal_measurements(
        calibration, case["program"], densities
    )

    assert set(measurements) == set(case["expected_measurements"])
    assert set(traces) == set(case["expected_measurements"])
    for label, expected in case["expected_measurements"].items():
        assert measurements[label] == pytest.approx(expected, abs=1.0e-12)
        assert traces[label][-1] == pytest.approx(expected, abs=1.0e-12)


def test_two_qubit_lowering_runs_and_decodes_product_density() -> None:
    fixture = _fixture()
    case = fixture["cases"][0]
    result = run_qcis(
        case["program"],
        calibration=fixture["calibration"],
    )

    assert result.final_density.shape == (36, 36)
    assert result.densities.shape == (61, 36, 36)
    np.testing.assert_allclose(
        result.final_density,
        result.final_density.conj().T,
        atol=1.0e-10,
    )
    assert np.trace(result.final_density) == pytest.approx(1.0, abs=1.0e-10)
    np.testing.assert_allclose(
        result.populations,
        np.diag(result.final_density).real,
        atol=1.0e-10,
    )
    expected_labels = {
        f"measurement_Q01_Q02_{bits}" for bits in ("00", "01", "10", "11")
    }
    assert set(result.measurements) == expected_labels
    assert sum(result.measurements.values()) == pytest.approx(1.0, abs=1.0e-10)
    assert result.measurements["measurement_Q01_Q02_00"] == pytest.approx(
        1.0, abs=1.0e-2
    )


@pytest.mark.parametrize(
    "rejection",
    [
        case
        for case in _fixture()["rejections"]
        if case["name"] != "uncalibrated_mode_direct"
    ],
    ids=lambda case: case["name"],
)
def test_unsupported_combinations_are_rejected(rejection: dict) -> None:
    fixture = _fixture()
    key = rejection["calibration"]
    calibration = (
        fixture["calibration"]
        if key == "two_qubit"
        else fixture["rejection_calibrations"][key]
    )
    with pytest.raises(CircuitError) as excinfo:
        run_qcis(rejection["program"], calibration=calibration)
    message = str(excinfo.value)
    for needle in rejection["error_contains"]:
        assert needle in message, (rejection["name"], needle, message)
