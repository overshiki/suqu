"""Tests for the generic `suqu` namespace and the AshN Python path."""

from __future__ import annotations

import json
import math

import pytest

import suqu_experiment as sx
from suqu_experiment.ashn import AshnFormatError, AshnProgram, build_ashn_calibration
from suqu_experiment.suqu import (
    AbstractProgram,
    CompiledProgram,
    SuquCompileError,
    UnsupportedSelection,
    compile_program,
    infer_format,
    run_program,
    validate_selection,
)


def _device() -> sx.Transmon:
    return sx.Transmon(ec=sx.ghz(0.22), ej=sx.ghz(15.0), levels=3)


def _ashn_cal(frame: str = "rotating") -> dict:
    device = _device()
    return build_ashn_calibration(
        {"Q01": device, "Q02": device}, frame=frame
    )


def test_namespace_and_format_target_selection():
    assert sx.SUPPORTED_FORMATS == ("qcis", "suqu-json", "ashn-json")
    assert sx.SUPPORTED_TARGETS == ("qcis", "ashn")
    assert sx.allowed_targets("ashn-json") == ("ashn",)
    assert sx.allowed_targets("qcis") == ("qcis",)
    assert sx.allowed_targets("suqu-json") == ("qcis", "ashn")

    with pytest.raises(UnsupportedSelection):
        validate_selection("ashn-json", "qcis")
    with pytest.raises(UnsupportedSelection):
        validate_selection("qcis", "ashn")
    with pytest.raises(UnsupportedSelection):
        validate_selection("unknown", "ashn")

    program = AbstractProgram().u3("Q01", 0.4, 0.0, 0.0)
    assert infer_format(program, "ashn") == "suqu-json"
    assert infer_format(AshnProgram(), "ashn") == "ashn-json"
    assert infer_format({"operations": [{"op": "Abstract.B", "qubits": ["Q01", "Q02"]}]}, "ashn") == "suqu-json"
    assert infer_format({"operations": [{"op": "Ashn.B", "qubits": ["Q01", "Q02"]}]}, "ashn") == "ashn-json"
    assert infer_format("X2P Q01\nB Q01\nM Q01\n", "qcis") == "qcis"


def test_build_ashn_calibration_schema():
    calibration = _ashn_cal("lab")
    assert calibration["frame"] == "lab"
    assert calibration["levels"] == [2, 2]
    assert list(calibration["qubits"]) == ["Q01", "Q02"]
    q01 = calibration["qubits"]["Q01"]
    assert q01["mode"] == 0
    assert q01["frequency_ghz"] == pytest.approx(4.9295463, abs=1e-5)
    assert q01["pi_half"]["shape"] == "cosine"
    assert q01["pi_half"]["duration_ns"] == pytest.approx(20.0)
    assert q01["pi"]["duration_ns"] == pytest.approx(40.0)
    pair = calibration["pairs"]["P01"]
    assert pair["qubits"] == ["Q01", "Q02"]
    assert pair["exchange_over_2pi_ghz"] == pytest.approx(6.25e-3)
    assert pair["b"]["omega1_over_2pi_ghz"] == pytest.approx(2.238 * 6.25e-3)
    assert pair["b"]["omega2_over_2pi_ghz"] == pytest.approx(0.0)
    assert pair["b"]["detuning_over_2pi_ghz"] == pytest.approx(0.0)
    assert pair["b"]["duration_ns"] == pytest.approx(40.0)

    # Equally resonant qubits are required for an exchange pair.
    other = sx.Transmon(ec=sx.ghz(0.20), ej=sx.ghz(16.0), levels=3)
    with pytest.raises(ValueError):
        build_ashn_calibration({"Q01": _device(), "Q02": other})
    with pytest.raises(ValueError):
        build_ashn_calibration({"bad-name": _device()})


def test_ashn_native_pi_half_and_trace_decoding():
    calibration = _ashn_cal()
    program = (
        AshnProgram()
        .pi_half("Q01", 0.0)
        .barrier("Q01")
        .measure("Q01")
    )
    compiled = compile_program(program, target="ashn", calibration=calibration)
    assert isinstance(compiled, CompiledProgram)
    assert compiled.format == "ashn-json"
    assert compiled.target == "ashn"
    assert compiled.ir["version"] == 1

    result = run_program(program, target="ashn", calibration=calibration)
    assert result.format == "ashn-json"
    assert result.target == "ashn"
    assert result.source == program.text()
    assert result.evolution_key == "ashn_evolution"
    assert set(result.measurements) == {"measurement_Q01_0", "measurement_Q01_1"}
    assert result.measurements["measurement_Q01_0"] == pytest.approx(0.5, abs=1e-6)
    assert result.measurements["measurement_Q01_1"] == pytest.approx(0.5, abs=1e-6)
    assert result.final_state is not None
    assert result.populations is not None
    assert result.populations.sum() == pytest.approx(1.0, abs=1e-9)
    assert result.time_points is not None
    assert result.time_points[-1] == pytest.approx(20.0)
    for label, trace in result.measurement_traces.items():
        assert trace[-1] == pytest.approx(result.measurements[label], abs=1e-9)


def test_ashn_parameterized_and_lab_frame_run():
    calibration = _ashn_cal("lab")
    program = (
        AshnProgram()
        .ashn(
            "Q01",
            "Q02",
            omega1_over_2pi_ghz=0.008,
            omega2_over_2pi_ghz=0.004,
            detuning_over_2pi_ghz=-0.001,
            duration_ns=20.0,
        )
        .barrier("Q01", "Q02")
        .measure("Q01", "Q02")
    )
    result = run_program(program, target="ashn", calibration=calibration)
    assert result.frame == "lab"
    assert result.measurements == pytest.approx(
        {
            "measurement_Q01_Q02_00": result.measurements["measurement_Q01_Q02_00"],
            "measurement_Q01_Q02_01": result.measurements["measurement_Q01_Q02_01"],
            "measurement_Q01_Q02_10": result.measurements["measurement_Q01_Q02_10"],
            "measurement_Q01_Q02_11": result.measurements["measurement_Q01_Q02_11"],
        }
    )
    assert sum(result.measurements.values()) == pytest.approx(1.0, abs=1e-7)
    assert all(value >= -1e-12 for value in result.measurements.values())


def test_abstract_suqu_json_to_ashn_measurements():
    calibration = _ashn_cal()
    theta, phi, lam = 0.7, 0.2, -0.3
    program = (
        AbstractProgram()
        .u3("Q01", theta, phi, lam)
        .barrier("Q01")
        .measure("Q01")
    )
    result = run_program(program, target="ashn", calibration=calibration)
    assert result.format == "suqu-json"
    assert result.target == "ashn"
    expected_1 = math.sin(theta / 2.0) ** 2
    assert result.measurements["measurement_Q01_0"] == pytest.approx(
        1.0 - expected_1, abs=5e-5
    )
    assert result.measurements["measurement_Q01_1"] == pytest.approx(
        expected_1, abs=5e-5
    )

    b_program = (
        AbstractProgram()
        .b("Q01", "Q02")
        .barrier("Q01", "Q02")
        .measure("Q01", "Q02")
    )
    b_result = run_program(b_program, target="ashn", calibration=calibration)
    assert set(b_result.measurements) == {
        "measurement_Q01_Q02_00",
        "measurement_Q01_Q02_01",
        "measurement_Q01_Q02_10",
        "measurement_Q01_Q02_11",
    }
    assert sum(b_result.measurements.values()) == pytest.approx(1.0, abs=1e-7)


def test_generic_qcis_path_matches_run_qcis():
    device = _device()
    calibration = sx.build_qcis_calibration(
        device, default_shape="cosine", default_duration_ns=20.0
    )
    circuit = sx.circuit_from_terms(0.22, 15.0, 1e-6)
    source = "X2P Q01\nB Q01\nM Q01\n"
    direct = sx.run_qcis(source, calibration=calibration, circuit=circuit)
    generic = run_program(
        source,
        format="qcis",
        target="qcis",
        calibration=calibration,
        circuit=circuit,
    )
    assert generic.format == "qcis"
    assert generic.target == "qcis"
    assert generic.measurements == pytest.approx(direct.measurements, abs=1e-12)
    assert set(generic.measurement_traces) == set(direct.measurement_traces)
    for label in direct.measurement_traces:
        assert generic.measurement_traces[label] == pytest.approx(
            direct.measurement_traces[label], abs=1e-12
        )


def test_compile_errors_and_validation():
    calibration = _ashn_cal()
    with pytest.raises(UnsupportedSelection):
        compile_program("X2P Q01\n", format="qcis", target="ashn", calibration=calibration)
    with pytest.raises(ValueError):
        compile_program(AshnProgram(), target="ashn")
    bad = {"operations": [{"op": "Ashn.NotAGate", "qubits": ["Q01"]}]}
    with pytest.raises(SuquCompileError) as caught:
        compile_program(bad, format="ashn-json", target="ashn", calibration=calibration)
    assert "unknown AshN physical operation" in str(caught.value)
    with pytest.raises(AshnFormatError):
        AshnProgram().pi_half("bad-name", 0.0)
    with pytest.raises(ValueError):
        AshnProgram().ashn(
            "Q01", "Q02", omega1_over_2pi_ghz=0.01,
            duration_ns=-1.0,
        )
    parsed = json.loads(AshnProgram().pi_half("Q01").text())
    assert parsed["operations"][0]["op"] == "Ashn.PiHalf"
