"""P136: independent SciPy/NumPy validation of the LRU/RST physical model."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from suqu_experiment.ir import Program
from suqu_experiment.qcis import (
    QcisResult,
    _decode_density_payload,
    _density_terminal_measurements,
    run_qcis,
)
from suqu_experiment.run import Engine
from suqu_experiment.suqu import CompiledProgram, _decode_result

FIXTURE = (
    Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "p136_reset_physics.json"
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


def _run_direct_case(case: dict) -> np.ndarray:
    dim = int(case["dim"])
    program = Program()
    static = program.literal_matrix(np.zeros((dim, dim), dtype=complex))
    drive_indices = [
        program.literal_matrix(_matrix(entries, dim))
        for entries in case["drive_operators"]
    ]
    collapse_indices = [
        program.literal_matrix(_matrix(case["collapse_operator"], dim))
    ]
    ket = np.zeros(dim, dtype=complex)
    ket[int(case["initial_basis_index"])] = 1.0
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


def _assert_close(actual: np.ndarray, expected: np.ndarray, tol: dict) -> None:
    np.testing.assert_allclose(
        actual,
        expected,
        atol=float(tol["absolute"]),
        rtol=float(tol["relative"]),
    )


def test_direct_lindblad_cases_match_independent_scipy_fixture() -> None:
    fixture = _fixture()
    tol = fixture["tolerance"]
    cases = {case["name"]: case for case in fixture["cases"]}
    for name in (
        "f_lru_from_f0",
        "e_rst_from_e0",
        "rst_sequential_from_g0",
        "rst_sequential_from_e0",
        "rst_sequential_from_f0",
        "lru_on_g0",
        "lru_on_e0",
        "lru_kappa_low",
        "lru_kappa_high",
    ):
        case = cases[name]
        densities = _run_direct_case(case)
        expected = _density(case["expected_final_density"])
        assert densities.shape == (len(case["time_points"]), case["dim"], case["dim"])
        _assert_close(densities[-1], expected, tol)
        rho = densities[-1]
        assert np.allclose(rho, rho.conj().T, atol=1e-6)
        assert abs(np.trace(rho) - 1.0) <= 1e-6


def test_analytic_underdamped_and_overdamped_populations_match_engine() -> None:
    fixture = _fixture()
    tol = fixture["tolerance"]
    regimes = set()
    for case in fixture["analytic_cases"]:
        regimes.add(case["regime"])
        g_rad = float(case["drive_operators"][0][0][2])
        if case["regime"] == "underdamped":
            assert g_rad > case["kappa_per_ns"] / 4.0
        else:
            assert g_rad <= case["kappa_per_ns"] / 4.0
        densities = _run_direct_case(case)
        indices = [int(index) for index in case["analytic_indices"]]
        expected = case["expected_analytic_populations"]
        for slot, index in enumerate(indices):
            actual = np.real(densities[:, index, index])
            np.testing.assert_allclose(
                actual,
                expected[slot],
                atol=2e-4,
                rtol=2e-4,
            )
        final = _density(case["expected_final_density"])
        _assert_close(densities[-1], final, tol)
    assert regimes == {"underdamped", "overdamped"}


def test_rst_maps_g_e_f_to_ground_and_lru_preserves_computational_states() -> None:
    fixture = _fixture()
    tol = fixture["tolerance"]
    minimum = fixture["rst_mapping_min_ground_probability"]
    cases = {case["name"]: case for case in fixture["cases"]}

    def ground_probability(case: dict, rho: np.ndarray) -> float:
        levels = int(case["levels"])
        return float(sum(np.real(rho[r, r]) for r in range(levels)))

    for name in (
        "rst_sequential_from_g0",
        "rst_sequential_from_e0",
        "rst_sequential_from_f0",
    ):
        case = cases[name]
        rho = _run_direct_case(case)[-1]
        assert ground_probability(case, rho) >= minimum

    for name, index in (("lru_on_g0", 0), ("lru_on_e0", 3)):
        case = cases[name]
        rho = _run_direct_case(case)[-1]
        expected = np.zeros((case["dim"], case["dim"]), dtype=complex)
        expected[index, index] = 1.0
        _assert_close(rho, expected, tol)

    low = _run_direct_case(cases["lru_kappa_low"])[-1]
    high = _run_direct_case(cases["lru_kappa_high"])[-1]
    levels = int(cases["lru_kappa_low"]["levels"])
    excited_index = levels + 1
    assert np.real(low[excited_index, excited_index]) > np.real(
        high[excited_index, excited_index]
    ) + 0.1


def test_truncation_convergence_and_padding_subpulse_ordering() -> None:
    fixture = _fixture()
    tol = fixture["tolerance"]
    assert fixture["truncation_convergence_3_vs_4"] <= 1e-6
    cases = {case["name"]: case for case in fixture["truncation_cases"]}
    for name in ("truncation_levels_2", "truncation_levels_3", "truncation_levels_4"):
        case = cases[name]
        densities = _run_direct_case(case)
        _assert_close(densities[-1], _density(case["expected_final_density"]), tol)
        selected = case["expected_selected_populations"]
        actual_selected = [
            float(np.real(densities[-1, int(index), int(index)]))
            for index in selected
        ]
        expected_selected = [float(value) for value in selected.values()]
        np.testing.assert_allclose(actual_selected, expected_selected, atol=2e-4)

    for case in fixture["cases"]:
        if not case["name"].startswith("rst_sequential"):
            continue
        pulses = case["pulses"]
        assert [pulse["kind"] for pulse in pulses] == ["f_lru", "e_rst"]
        assert pulses[1]["start_ns"] == pytest.approx(
            pulses[0]["start_ns"] + pulses[0]["descriptor"]["duration_ns"]
        )
        samples = np.asarray(case["drive_samples"])
        times = np.asarray(case["time_points"], dtype=float)
        for row_samples, pulse in zip(samples, pulses):
            start = pulse["start_ns"]
            padding = pulse["descriptor"]["padding_ns"]
            duration = pulse["descriptor"]["duration_ns"]
            inside = (times >= start + padding - 1e-9) & (
                times <= start + duration - padding + 1e-9
            )
            assert np.all(row_samples[inside] == pytest.approx(1.0))
            assert np.all(row_samples[~inside] == pytest.approx(0.0))


def test_malformed_calibration_and_program_rejections() -> None:
    fixture = _fixture()
    base = fixture["calibration"]
    for case in fixture["invalid_cases"]:
        contains = case["error_contains"]
        needles = [contains] if isinstance(contains, str) else list(contains)
        if case["kind"] == "calibration_json":
            calibration = copy.deepcopy(base)
            qubit = calibration["qubits"]["Q01"]
            mutation = case["mutation"]
            if mutation == "remove_resonator":
                qubit.pop("resonator")
            elif mutation == "kappa_zero":
                qubit["resonator"]["kappa_per_ns"] = 0.0
            elif mutation == "levels_one":
                qubit["resonator"]["levels"] = 1
            else:  # pragma: no cover - fixture guard
                raise AssertionError(mutation)
            with pytest.raises(Exception) as excinfo:
                run_qcis("LRU Q01\n", calibration=calibration)
        else:
            kwargs = {}
            if "frame" in case:
                kwargs["frame"] = case["frame"]
            with pytest.raises(Exception) as excinfo:
                run_qcis(case["program"], calibration=base, **kwargs)
        message = str(excinfo.value)
        for needle in needles:
            assert needle in message, (case["name"], needle, message)


def test_invalid_density_payloads_mixed_and_closed_system_behaviour() -> None:
    fixture = _fixture()
    for case in fixture["invalid_density_payloads"]:
        with pytest.raises(ValueError) as excinfo:
            _decode_density_payload(case["payload"])
        message = str(excinfo.value)
        expected = case["error_contains"]
        needles = [expected] if isinstance(expected, str) else list(expected)
        for needle in needles:
            assert needle in message, (case["name"], needle, message)
    with pytest.raises(ValueError):
        _decode_density_payload(
            {
                "time_points": [0.0],
                "densities": [[[float("nan"), 0.0], [0.0, 0.0]]],
            }
        )

    dim = 9
    good_density = [
        [[1.0 if (r == 0 and c == 0) else 0.0 for c in range(dim)] for r in range(dim)]
    ]
    good_state = [
        {"re": 1.0 if index == 0 else 0.0, "im": 0.0} for index in range(dim)
    ]
    values = {
        "qcis_evolution": {
            "kind": "density_evolution",
            "time_points": [0.0],
            "densities": good_density,
            "states": [good_state],
        }
    }
    compiled = CompiledProgram(
        format="qcis",
        target="qcis",
        frame="rotating",
        source="M Q01\n",
        calibration=fixture["calibration"],
        ir={},
        command=(),
        compile_seconds=0.0,
    )
    decoded = _decode_result(compiled, SimpleNamespace(values=values, raw={}))
    assert isinstance(decoded, QcisResult)
    assert decoded.densities is not None and decoded.states is not None
    assert decoded.final_density is not None
    assert decoded.final_state is not None
    assert decoded.measurements["measurement_Q01_0"] == pytest.approx(1.0)

    closed_values = {
        "evolution": {
            "kind": "evolution",
            "time_points": [0.0],
            "states": [good_state],
        }
    }
    closed = _decode_result(
        compiled, SimpleNamespace(values=closed_values, raw={})
    )
    assert closed.densities is None and closed.final_density is None
    assert closed.states is not None
    np.testing.assert_allclose(closed.populations, [1.0] + [0.0] * (dim - 1))


def test_frame_rotating_consistency() -> None:
    fixture = _fixture()
    base = fixture["calibration"]
    default = run_qcis("RST Q01\nB Q01\nM Q01\n", calibration=base)
    rotating = run_qcis(
        "RST Q01\nB Q01\nM Q01\n", calibration=base, frame="rotating"
    )
    assert default.densities is not None and rotating.densities is not None
    np.testing.assert_allclose(default.densities, rotating.densities, atol=1e-9)
    assert default.measurements == rotating.measurements
    assert default.terminal_probabilities == rotating.terminal_probabilities
