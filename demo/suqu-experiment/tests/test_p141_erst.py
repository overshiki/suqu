"""P141: standalone QCIS ERST instruction and sideband lowering."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from suqu_experiment.circuit import CircuitError
from suqu_experiment.ir import Program
from suqu_experiment.qcis import (
    QcisFormatError,
    QcisProgram,
    _decode_density_payload,
    format_qcis,
    run_qcis,
)
from suqu_experiment.run import Engine

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "p141_erst.json"
)


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text())


def _matrix(entries: list, dim: int) -> np.ndarray:
    matrix = np.zeros((dim, dim), dtype=complex)
    for row, col, re, im in entries:
        matrix[row, col] = complex(re, im)
    return matrix


def _density(value: list[list[dict]]) -> np.ndarray:
    return np.asarray(
        [[complex(cell["re"], cell["im"]) for cell in row] for row in value],
        dtype=complex,
    )


def _run_direct_case(case: dict, initial_index: int) -> np.ndarray:
    dim = int(case["dim"])
    program = Program()
    static = program.literal_matrix(
        _matrix(case["static_hamiltonian_sparse"], dim)
    )
    drive_indices = [
        program.literal_matrix(_matrix(entries, dim))
        for entries in case["drive_operators_sparse"]
    ]
    collapse_indices = [
        program.literal_matrix(_matrix(case["collapse_operator_sparse"], dim))
    ]
    ket = np.zeros(dim, dtype=complex)
    ket[initial_index] = 1.0
    evolve = program.evolve(
        static_hamiltonian_operand=static,
        drive_operands=drive_indices,
        drive_samples=[list(series) for series in case["drive_samples"]],
        time_points=list(case["time_points"]),
        initial_state=ket,
        collapse_operands=collapse_indices,
    )
    program.store("case", evolve)
    raw = Engine().run(program).values["case"]
    _, densities = _decode_density_payload(raw)
    return densities


def _assert_case(case: dict, fixture: dict, calibration: dict, *, run_compiled: bool) -> None:
    tolerance = float(fixture["tolerance"])
    if run_compiled:
        result = run_qcis(fixture["program"], calibration=calibration)
        expected_g0 = _density(case["expected_final_density_g0"])
        assert result.final_density.shape == expected_g0.shape
        np.testing.assert_allclose(
            result.final_density, expected_g0, atol=tolerance, rtol=0.0
        )
        assert len(result.densities) == len(case["time_points"])
        for label, expected in case["expected_measurements_g0"].items():
            assert result.measurements[label] == pytest.approx(
                expected, abs=tolerance
            )
        for label in case["expected_measurements_g0"]:
            assert label in result.measurements

    expected_e0 = _density(case["expected_final_density_e0"])
    densities = _run_direct_case(case, int(case["initial_e0_index"]))
    np.testing.assert_allclose(
        densities[-1], expected_e0, atol=tolerance, rtol=0.0
    )
    levels = int(case["levels"])
    for label, expected in case["expected_measurements_e0"].items():
        qubit_level = int(label.rsplit("_", 1)[1])
        probability = sum(
            complex(densities[-1, qubit_level * levels + r, qubit_level * levels + r]).real
            for r in range(levels)
        )
        assert probability == pytest.approx(expected, abs=tolerance)


def test_rwa_erst_matches_independent_reference() -> None:
    fixture = _fixture()
    _assert_case(
        fixture["rwa"],
        fixture,
        fixture["calibration"],
        run_compiled=True,
    )


def test_flux_modulated_erst_matches_independent_reference() -> None:
    fixture = _fixture()
    _assert_case(
        fixture["flux"],
        fixture,
        fixture["flux_calibration"],
        run_compiled=True,
    )


def test_erst_builder_and_line_validation() -> None:
    assert QcisProgram().erst("Q01").text() == "ERST Q01\n"
    assert QcisProgram().gate("ERST", "Q01").text() == "ERST Q01\n"
    assert QcisProgram().erst("Q01").rst("Q02").text() == "ERST Q01\nRST Q02\n"
    assert format_qcis(["ERST Q01"]) == "ERST Q01\n"
    with pytest.raises(QcisFormatError):
        QcisProgram().erst("G01")
    with pytest.raises(CircuitError) as info:
        run_qcis("ERST\n", calibration=_fixture()["calibration"])
    assert "takes exactly one Q target" in str(info.value)
    with pytest.raises(CircuitError) as info:
        run_qcis("ERST Q01 Q02\n", calibration=_fixture()["calibration"])
    assert "takes exactly one Q target" in str(info.value)
    with pytest.raises(QcisFormatError) as info:
        format_qcis(["ERST G01"])
    assert "invalid qubit target" in str(info.value)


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
