"""Tests for the Python QCIS front end (`suqu_experiment.qcis`)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

import suqu_experiment as sx
from suqu_experiment import qcis
from suqu_experiment.circuit import CircuitError
from suqu_experiment.qcis import (
    QcisCoupler,
    QcisFormatError,
    QcisProgram,
    build_calibration,
    format_qcis,
    make_envelope,
    run_qcis,
)
from suqu_experiment.run import EngineNotFound


def make_device(ec: float = 0.22, ej: float = 15.0, el: float = 1e-6) -> sx.Transmon:
    return sx.Transmon(
        ec=sx.Frequency(ec), ej=sx.Frequency(ej), el=sx.Frequency(el), levels=3
    )


def _circuit_for(device: sx.Transmon) -> dict:
    return sx.circuit_from_terms(
        device.ec.value_2pi_ghz,
        device.ej.value_2pi_ghz,
        device.el.value_2pi_ghz,
    )


def _calibrated(device: sx.Transmon, *, duration: float = 200.0) -> dict:
    return build_calibration(
        device,
        default_shape="cosine",
        default_duration_ns=duration,
    )


class _SinglePulse(sx.Experiment):
    """Small hand-built single-pulse experiment built from Envelope/Sequence."""

    name = "single_pulse"

    def __init__(
        self,
        device: sx.Transmon,
        *,
        shape: str = "square",
        duration: float = 20.0,
        amplitude: float = 0.5,
        phase: float = 0.0,
        drag: float = 0.0,
        frame: str = "rotating",
        dt: float | None = None,
    ) -> None:
        super().__init__(device, frame=frame, dt=dt)
        self._envelope = sx.Envelope(
            shape, duration, amplitude=amplitude, drag=drag, phase=phase
        )

    @property
    def sweep_name(self) -> str:
        return "pulse"

    def _cases(self) -> list[tuple[float, sx.Sequence]]:
        return [(0.0, sx.Sequence([self._envelope]))]


class _PulseSequence(sx.Experiment):
    """Hand-built multi-pulse experiment with explicit starts and phases."""

    name = "pulse_sequence"

    def __init__(
        self,
        device: sx.Transmon,
        envelopes: list[dict],
        *,
        frame: str = "rotating",
        dt: float | None = None,
    ) -> None:
        super().__init__(device, frame=frame, dt=dt)
        self._envelopes = [sx.Envelope(**envelope) for envelope in envelopes]

    @property
    def sweep_name(self) -> str:
        return "pulse"

    def _cases(self) -> list[tuple[float, sx.Sequence]]:
        return [(0.0, sx.Sequence(self._envelopes))]


_GATE_SPECS = [
    ("X", "X", False, 0.0, "X"),
    ("Y", "Y", False, math.pi / 2.0, "X"),
    ("X2P", "X2P", True, 0.0, "X2P"),
    ("X2M", "X2M", True, math.pi, "X2P"),
    ("Y2P", "Y2P", True, math.pi / 2.0, "X2P"),
    ("Y2M", "Y2M", True, -math.pi / 2.0, "X2P"),
]


@pytest.mark.parametrize(
    "name,gate,half,phase,reference",
    _GATE_SPECS,
    ids=[spec[0] for spec in _GATE_SPECS],
)
def test_single_qubit_gates_match_demo_rabi_path(name, gate, half, phase, reference):
    device = make_device()
    calibration = _calibrated(device)
    circuit = _circuit_for(device)
    key = "pi_half" if half else "pi"
    envelope = calibration["qubits"]["Q01"][key]

    result = run_qcis(
        f"{gate} Q01\nB Q01\nM Q01\n",
        calibration=calibration,
        circuit=circuit,
    )
    assert set(result.measurements) == {"measurement_Q01_0", "measurement_Q01_1"}
    qcis_pop = result.populations
    assert qcis_pop is not None
    assert qcis_pop.shape == (3,)
    assert qcis_pop.sum() == pytest.approx(1.0, abs=1e-9)
    assert result.measurements["measurement_Q01_0"] == pytest.approx(
        qcis_pop[0], abs=1e-9
    )
    assert result.measurements["measurement_Q01_1"] == pytest.approx(
        qcis_pop[1], abs=1e-9
    )
    assert 0.0 <= sum(result.measurements.values()) <= 1.0 + 1e-9

    demo = _SinglePulse(
        device,
        shape=envelope["shape"],
        duration=envelope["duration_ns"],
        amplitude=envelope["peak_amp"],
        drag=envelope.get("drag_coeff", 0.0),
        phase=phase,
        frame="rotating",
        dt=0.05,
    ).run()
    assert qcis_pop == pytest.approx(demo.populations[0], abs=2e-5)

    # A calibrated rotating-frame gate reaches the intended excitation; the
    # slight shortfall for pi pulses is the AC Stark shift from the 1-2 coupling.
    if half:
        assert 0.4 < result.measurements["measurement_Q01_1"] < 0.6
    else:
        assert result.measurements["measurement_Q01_1"] > 0.99

    # Gate phase labels act as virtual-Z rotations on the stored state: Y is
    # X followed by exp(-i * pi/2 * number); X2M/Y2P/Y2M likewise relative to X2P.
    reference_result = result
    if gate != reference:
        reference_result = run_qcis(
            f"{reference} Q01\nB Q01\nM Q01\n",
            calibration=calibration,
            circuit=circuit,
        )
    assert result.final_state is not None
    assert reference_result.final_state is not None
    levels = np.arange(result.final_state.shape[0])
    expected = reference_result.final_state * np.exp(-1j * phase * levels)
    assert result.final_state == pytest.approx(expected, abs=1e-5)


def test_barrier_idle_timing_and_demo_equivalence():
    device = make_device()
    calibration = _calibrated(device)
    circuit = _circuit_for(device)

    plain = run_qcis(
        "X Q01\nB Q01\nM Q01\n", calibration=calibration, circuit=circuit
    )
    with_idle = run_qcis(
        "X Q01\nB Q01\nI Q01 50\nB Q01\nM Q01\n",
        calibration=calibration,
        circuit=circuit,
    )
    double_idle = run_qcis(
        "X Q01\nB Q01\nI Q01 50\nB Q01\nI Q01 25\nB Q01\nM Q01\n",
        calibration=calibration,
        circuit=circuit,
    )
    two_pulses = run_qcis(
        "X Q01\nB Q01\nX Q01\nB Q01\nM Q01\n",
        calibration=calibration,
        circuit=circuit,
    )

    assert plain.time_points[-1] == pytest.approx(200.0)
    assert with_idle.time_points[-1] == pytest.approx(250.0)
    assert double_idle.time_points[-1] == pytest.approx(275.0)
    assert two_pulses.time_points[-1] == pytest.approx(400.0)
    assert np.allclose(np.diff(with_idle.time_points), 0.05, atol=1e-9)

    # In the rotating frame the free Hamiltonian is diagonal in the eigenbasis,
    # so an idle preserves populations while adding exactly the requested time.
    assert with_idle.populations == pytest.approx(plain.populations, abs=1e-8)
    assert double_idle.populations == pytest.approx(plain.populations, abs=1e-8)
    assert with_idle.measurements == pytest.approx(plain.measurements, abs=1e-8)

    envelope = calibration["qubits"]["Q01"]["pi"]
    demo = _SinglePulse(
        device,
        shape=envelope["shape"],
        duration=envelope["duration_ns"],
        amplitude=envelope["peak_amp"],
        phase=0.0,
        frame="rotating",
        dt=0.05,
    ).run()
    assert plain.populations == pytest.approx(demo.populations[0], abs=2e-5)
    assert with_idle.measurements["measurement_Q01_1"] == pytest.approx(
        demo.populations[0][1], abs=2e-5
    )
    assert plain.measurements["measurement_Q01_1"] == pytest.approx(
        demo.populations[0][1], abs=2e-5
    )


def test_virtual_z_and_gate_phase_sequence():
    device = make_device()
    calibration = _calibrated(device)
    circuit = _circuit_for(device)
    half = calibration["qubits"]["Q01"]["pi_half"]

    # X2P then X2M (drive phase pi, a virtual-Z of pi) cancels the rotation.
    echo = run_qcis(
        "X2P Q01\nB Q01\nX2M Q01\nB Q01\nM Q01\n",
        calibration=calibration,
        circuit=circuit,
    )
    assert echo.time_points[-1] == pytest.approx(400.0)
    assert echo.measurements["measurement_Q01_0"] > 0.99

    # X2P then Y2P: the second pulse's phase pi/2 is virtual-Z in the rotating
    # frame and must match the hand-built demo sequence with envelope phases.
    seq = run_qcis(
        "X2P Q01\nB Q01\nY2P Q01\nB Q01\nM Q01\n",
        calibration=calibration,
        circuit=circuit,
    )
    assert seq.time_points[-1] == pytest.approx(400.0)
    demo_seq = _PulseSequence(
        device,
        [
            {
                "shape": half["shape"],
                "duration": half["duration_ns"],
                "amplitude": half["peak_amp"],
                "phase": 0.0,
                "start": 0.0,
            },
            {
                "shape": half["shape"],
                "duration": half["duration_ns"],
                "amplitude": half["peak_amp"],
                "phase": math.pi / 2.0,
                "start": half["duration_ns"],
            },
        ],
        frame="rotating",
        dt=0.05,
    ).run()
    assert seq.populations == pytest.approx(demo_seq.populations[0], abs=2e-5)
    assert seq.measurements["measurement_Q01_0"] == pytest.approx(
        seq.populations[0], abs=1e-9
    )
    assert seq.measurements["measurement_Q01_1"] == pytest.approx(
        seq.populations[1], abs=1e-9
    )

    single = run_qcis(
        "X2P Q01\nB Q01\nM Q01\n", calibration=calibration, circuit=circuit
    )
    assert single.final_state is not None and seq.final_state is not None
    assert not np.allclose(single.final_state, seq.final_state)


def test_format_qcis_and_program_builder():
    program = QcisProgram()
    program.comment("demo")
    program.gate("X", "Q01").barrier("Q01", "Q02").idle("Q01", 12.5).gate("Y2M", "Q02")
    program.measure("Q01", "Q02")
    text = program.text()
    assert text.endswith("\n")
    assert "X Q01" in text and "B Q01 Q02" in text and "I Q01 12.5" in text
    assert "Y2M Q02" in text and "M Q01 Q02" in text
    assert format_qcis(["X Q01", "CZ G0102", "M Q01 Q02"]) == "X Q01\nCZ G0102\nM Q01 Q02\n"
    with pytest.raises(QcisFormatError):
        program.gate("RZ", "Q01")
    assert format_qcis(["XY Q01 0.1"]) == "XY Q01 0.1\n"
    assert format_qcis(["RZ Q01 0.25"]) == "RZ Q01 0.25\n"
    with pytest.raises(QcisFormatError):
        format_qcis(["X G0102"])
    with pytest.raises(QcisFormatError):
        format_qcis(["I Q01 0"])


def test_p126_measure_alias_and_deferred_opcodes():
    fixture = json.loads(
        (
            Path(__file__).resolve().parents[3]
            / "tests"
            / "fixtures"
            / "p126_qcis_aliases.json"
        ).read_text()
    )
    for program in fixture["valid_programs"]:
        assert format_qcis(program) == program
    for case in fixture["builder_gate_cases"]:
        built = (
            QcisProgram()
            .gate(case["opcode"], case["qubit"], *case["arguments"])
            .text()
        )
        assert built == case["text"] + "\n"
    for case in fixture["invalid_programs"]:
        with pytest.raises(QcisFormatError) as exc:
            format_qcis(case["program"])
        assert str(exc.value) == case["error"]
    for case in fixture["deferred_opcodes"]:
        with pytest.raises(QcisFormatError) as exc:
            format_qcis(case["program"])
        assert str(exc.value) == case["error"]
    program = QcisProgram()
    program.gate("Z", "Q01").gate("XY2M", "Q01", 0.35).gate("H", "Q02")
    program.cnot("Q01", "Q02")
    program.measure("Q01", "Q02", opcode="MEASURE")
    assert program.text() == (
        "Z Q01\nXY2M Q01 0.35\nH Q02\nCNOT Q01 Q02\nMEASURE Q01 Q02\n"
    )
    with pytest.raises(QcisFormatError) as exc:
        format_qcis(["M Q01", "B Q01", "MEASURE Q02"])
    assert str(exc.value) == (
        "QCIS line 3: only one terminal measurement M is allowed"
    )
    with pytest.raises(QcisFormatError) as exc:
        format_qcis(["MEASURE Q01", "X Q01"])
    assert str(exc.value) == "QCIS line 2: instruction after terminal measurement M"
    with pytest.raises(QcisFormatError):
        QcisProgram().cnot("Q01", "Q01")
    with pytest.raises(QcisFormatError):
        QcisProgram().measure()
    with pytest.raises(QcisFormatError):
        QcisProgram().barrier("Q01", "Q01")


def test_build_calibration_from_transmon_and_two_level():
    device = make_device()
    calibration = build_calibration(
        {"Q01": device, "Q02": device},
        pi=make_envelope("square", 20.0, 0.5),
        pi_half=make_envelope("gaussian", 12.0, 0.25, sigma=3.0),
        couplers=[
            QcisCoupler(
                "G0102",
                ("Q01", "Q02"),
                target_mode=0,
                flux=make_envelope("cosine", 16.0, 0.04),
            )
        ],
    )
    assert calibration["frame"] == "rotating"
    q01 = calibration["qubits"]["Q01"]
    assert q01["mode"] == 0
    assert q01["f01_ghz"] == pytest.approx(device.f01.ghz)
    assert q01["pi"]["peak_amp"] == pytest.approx(0.5)
    assert q01["pi_half"]["shape"] == "gaussian"
    assert "G0102" in calibration["couplers"]
    assert calibration["couplers"]["G0102"]["qubits"] == ["Q01", "Q02"]
    assert calibration["couplers"]["G0102"]["flux"]["peak_amp"] == pytest.approx(0.04)

    two_level = sx.TwoLevel(frequency=sx.Frequency(5.0))
    two_cal = build_calibration(two_level, default_shape="cosine", default_duration_ns=10.0)
    q = two_cal["qubits"]["Q01"]
    assert q["f01_ghz"] == pytest.approx(two_level.f01.ghz)
    assert q["pi"]["shape"] == "cosine"
    assert q["pi"]["duration_ns"] == pytest.approx(10.0)
    assert q["pi"]["peak_amp"] > 0.0

    with pytest.raises(ValueError):
        build_calibration(device, pi=make_envelope("unknown", 10.0, 0.5))
    with pytest.raises(ValueError):
        make_envelope("square", 0.0, 0.5)
    with pytest.raises(ValueError):
        build_calibration({"X1": device})


def test_flux_table_and_slepian_envelopes():
    table = make_envelope(
        "table",
        20.0,
        0.05,
        points=[[0.0, 0.0], [5.0, 0.4], [12.0, 1.0], [20.0, 0.0]],
    )
    assert table == {
        "shape": "table",
        "duration_ns": 20.0,
        "peak_amp": 0.05,
        "drag_coeff": 0.0,
        "points": [[0.0, 0.0], [5.0, 0.4], [12.0, 1.0], [20.0, 0.0]],
    }
    slepian = make_envelope("slepian", 15.0, 0.08, time_bandwidth=3.0, terms=16)
    assert slepian["shape"] == "slepian"
    assert slepian["time_bandwidth"] == pytest.approx(3.0)
    assert slepian["terms"] == 16
    assert "points" not in slepian

    device = make_device()
    calibration = build_calibration(
        {"Q01": device, "Q02": device},
        pi=make_envelope("square", 20.0, 0.5),
        pi_half=make_envelope("square", 20.0, 0.25),
        couplers=[
            QcisCoupler("G0102", ("Q01", "Q02"), target_mode=0, flux=table),
            QcisCoupler("G0203", ("Q02", "Q01"), target_mode=0, flux=slepian),
        ],
    )
    assert calibration["couplers"]["G0102"]["flux"] == table
    assert calibration["couplers"]["G0203"]["flux"] == slepian

    with pytest.raises(ValueError, match="strictly increasing"):
        make_envelope(
            "table", 10.0, 0.1, points=[[0.0, 0.0], [6.0, 1.0], [5.0, 0.5], [10.0, 0.0]]
        )
    with pytest.raises(ValueError, match="start at 0"):
        make_envelope("table", 10.0, 0.1, points=[[0.5, 0.0], [10.0, 0.0]])
    with pytest.raises(ValueError, match="end at duration_ns"):
        make_envelope("table", 10.0, 0.1, points=[[0.0, 0.0], [9.0, 0.0]])
    with pytest.raises(ValueError, match="at least two"):
        make_envelope("table", 10.0, 0.1, points=[[0.0, 0.0]])
    with pytest.raises(ValueError, match="drag_coeff"):
        make_envelope(
            "table", 10.0, 0.1, points=[[0.0, 0.0], [10.0, 0.0]], drag_coeff=0.01
        )
    with pytest.raises(ValueError, match="sigma"):
        make_envelope(
            "table", 10.0, 0.1, points=[[0.0, 0.0], [10.0, 0.0]], sigma=1.0
        )
    with pytest.raises(ValueError, match="time_bandwidth"):
        make_envelope("slepian", 10.0, 0.1, time_bandwidth=4.0, terms=8)
    with pytest.raises(ValueError, match="terms"):
        make_envelope("slepian", 10.0, 0.1, time_bandwidth=1.0, terms=1)
    with pytest.raises(ValueError, match="flux envelope"):
        build_calibration(device, pi=make_envelope("slepian", 10.0, 0.1, time_bandwidth=2.0, terms=8))
    with pytest.raises(ValueError, match="qubit gate"):
        build_calibration(device, default_shape="table")


def test_erf_flat_top_envelope_and_integral():
    envelope = make_envelope("erf_flat_top", 40.0, 0.7, rise_ns=4.0)
    assert envelope == {
        "shape": "erf_flat_top",
        "duration_ns": 40.0,
        "peak_amp": 0.7,
        "drag_coeff": 0.0,
        "rise_ns": 4.0,
    }
    device = make_device()
    calibration = build_calibration(device, pi=envelope, pi_half=envelope)
    assert calibration["qubits"]["Q01"]["pi"]["rise_ns"] == pytest.approx(4.0)
    assert calibration["qubits"]["Q01"]["pi_half"]["shape"] == "erf_flat_top"

    def shape_at(t: float) -> float:
        rise = 4.0
        width = 0.2123 * math.sqrt(2.0) * rise
        return 0.5 * (
            math.erf((t - rise / 2.0) / width)
            - math.erf((t - 40.0 + rise / 2.0) / width)
        )

    steps = 4000
    dt = 40.0 / steps
    quadrature = dt * (
        0.5 * (shape_at(0.0) + shape_at(40.0))
        + sum(shape_at(i * dt) for i in range(1, steps))
    )
    assert qcis.envelope_integral(envelope) == pytest.approx(quadrature, rel=1e-7)

    with pytest.raises(ValueError, match="requires rise_ns"):
        make_envelope("erf_flat_top", 40.0, 0.7)
    with pytest.raises(ValueError, match="positive"):
        make_envelope("erf_flat_top", 40.0, 0.7, rise_ns=0.0)
    with pytest.raises(ValueError, match=r"2\*rise_ns < duration_ns"):
        make_envelope("erf_flat_top", 10.0, 0.7, rise_ns=5.0)
    with pytest.raises(ValueError, match="only valid for shape"):
        make_envelope("cosine", 40.0, 0.7, rise_ns=4.0)
    with pytest.raises(ValueError, match="only valid for shape"):
        make_envelope(
            "table",
            40.0,
            0.7,
            points=[[0.0, 0.0], [40.0, 0.0]],
            rise_ns=4.0,
        )


@pytest.mark.parametrize("flux_kind", ["table", "slepian"])
def test_cz_with_sampled_flux_envelope_runs(flux_kind):
    device = make_device()
    if flux_kind == "table":
        flux = make_envelope(
            "table",
            20.0,
            0.05,
            points=[[0.0, 0.0], [4.0, 0.5], [10.0, 1.0], [16.0, 0.5], [20.0, 0.0]],
        )
    else:
        flux = make_envelope("slepian", 20.0, 0.05, time_bandwidth=3.0, terms=16)
    calibration = build_calibration(
        {"Q01": device, "Q02": device},
        pi=make_envelope("square", 20.0, 0.5),
        pi_half=make_envelope("square", 20.0, 0.25),
        couplers=[QcisCoupler("G0102", ("Q01", "Q02"), target_mode=0, flux=flux)],
    )
    c1 = sx.circuit_from_terms(0.22, 15.0, 1e-6)
    c2 = sx.circuit_from_terms(0.22, 15.0, 1e-6)
    cc = 2e-15
    circuit = {
        "structure_index": [1, 1],
        "capacitance": [
            [c1["capacitance"][0][0], -cc],
            [-cc, c2["capacitance"][0][0]],
        ],
        "inductance": [
            [c1["inductance"][0][0], 1e20],
            [1e20, c2["inductance"][0][0]],
        ],
        "resistance": [
            [c1["resistance"][0][0], 10000.0],
            [10000.0, c2["resistance"][0][0]],
        ],
        "flux": [[0.0, 0.0], [0.0, 0.0]],
        "trunc_ener_level": [3, 3],
        "junc_ratio": [[1.0, 1.0], [1.0, 1.0]],
    }
    result = run_qcis(
        "CZ G0102\nB Q01 Q02\nM Q01 Q02\n",
        calibration=calibration,
        circuit=circuit,
        frame="lab",
    )
    assert result.time_points[-1] == pytest.approx(20.0)
    assert set(result.measurements) == {
        "measurement_Q01_Q02_00",
        "measurement_Q01_Q02_01",
        "measurement_Q01_Q02_10",
        "measurement_Q01_Q02_11",
    }
    assert all(0.0 <= value <= 1.0 + 1e-9 for value in result.measurements.values())
    assert sum(result.measurements.values()) <= 1.0 + 1e-6


def test_coupler_qubit_phases_rad_metadata_and_validation():
    device = make_device()
    default = build_calibration(
        {"Q01": device, "Q02": device},
        pi=make_envelope("square", 20.0, 0.5),
        pi_half=make_envelope("square", 20.0, 0.25),
        couplers=[
            QcisCoupler(
                "G0102",
                ("Q01", "Q02"),
                target_mode=0,
                flux=make_envelope("square", 20.0, 0.05),
            )
        ],
    )
    assert "qubit_phases_rad" not in default["couplers"]["G0102"]

    with_phases = build_calibration(
        {"Q01": device, "Q02": device},
        pi=make_envelope("square", 20.0, 0.5),
        pi_half=make_envelope("square", 20.0, 0.25),
        couplers=[
            QcisCoupler(
                "G0102",
                ("Q01", "Q02"),
                target_mode=0,
                flux=make_envelope("square", 20.0, 0.05),
                qubit_phases_rad=(0.4, -0.25),
            )
        ],
    )
    assert with_phases["couplers"]["G0102"]["qubit_phases_rad"] == [0.4, -0.25]
    assert with_phases["couplers"]["G0102"]["qubits"] == ["Q01", "Q02"]

    mapping_phases = build_calibration(
        {"Q01": device, "Q02": device},
        pi=make_envelope("square", 20.0, 0.5),
        pi_half=make_envelope("square", 20.0, 0.25),
        couplers=[
            {
                "name": "G0102",
                "qubits": ["Q02", "Q01"],
                "target_mode": 0,
                "flux": make_envelope("square", 20.0, 0.05),
                "qubit_phases_rad": [0.1, 0.2],
            }
        ],
    )
    assert mapping_phases["couplers"]["G0102"]["qubit_phases_rad"] == [0.1, 0.2]

    for bad_phases in ([0.1], [0.1, 0.2, 0.3], [0.1, "x"], [0.1, float("nan")]):
        with pytest.raises(ValueError, match="qubit_phases_rad"):
            build_calibration(
                {"Q01": device, "Q02": device},
                pi=make_envelope("square", 20.0, 0.5),
                pi_half=make_envelope("square", 20.0, 0.25),
                couplers=[
                    QcisCoupler(
                        "G0102",
                        ("Q01", "Q02"),
                        target_mode=0,
                        flux=make_envelope("square", 20.0, 0.05),
                        qubit_phases_rad=bad_phases,
                    )
                ],
            )


def test_cli_applies_coupler_residual_phases_after_cz():
    device = make_device()
    c1 = sx.circuit_from_terms(0.22, 15.0, 1e-6)
    c2 = sx.circuit_from_terms(0.22, 15.0, 1e-6)
    cc = 2e-15
    circuit = {
        "structure_index": [1, 1],
        "capacitance": [
            [c1["capacitance"][0][0], -cc],
            [-cc, c2["capacitance"][0][0]],
        ],
        "inductance": [
            [c1["inductance"][0][0], 1e20],
            [1e20, c2["inductance"][0][0]],
        ],
        "resistance": [
            [c1["resistance"][0][0], 10000.0],
            [10000.0, c2["resistance"][0][0]],
        ],
        "flux": [[0.0, 0.0], [0.0, 0.0]],
        "trunc_ener_level": [3, 3],
        "junc_ratio": [[1.0, 1.0], [1.0, 1.0]],
    }
    program = "X2P Q01\nB Q01\nCZ G0102\nB Q01 Q02\nY2P Q01\nB Q01\nM Q01 Q02\n"

    def calibration_for(phases):
        return build_calibration(
            {"Q01": device, "Q02": device},
            pi=make_envelope("square", 20.0, 0.5),
            pi_half=make_envelope("square", 20.0, 0.25),
            couplers=[
                QcisCoupler(
                    "G0102",
                    ("Q01", "Q02"),
                    target_mode=0,
                    flux=make_envelope("square", 20.0, 0.05),
                    qubit_phases_rad=phases,
                )
            ],
        )

    baseline = run_qcis(
        program,
        calibration=calibration_for((0.0, 0.0)),
        circuit=circuit,
        frame="lab",
    )
    shifted = run_qcis(
        program,
        calibration=calibration_for((0.4, -0.25)),
        circuit=circuit,
        frame="lab",
    )
    assert set(baseline.measurements) == set(shifted.measurements)
    difference = max(
        abs(baseline.measurements[key] - shifted.measurements[key])
        for key in baseline.measurements
    )
    assert difference > 1e-3


def test_calibrated_two_qubit_cz_matches_hand_built_program():
    device = make_device()
    calibration = build_calibration(
        {"Q01": device, "Q02": device},
        default_shape="cosine",
        default_duration_ns=200.0,
        couplers=[
            QcisCoupler(
                "G0102",
                ("Q01", "Q02"),
                target_mode=0,
                flux=make_envelope("square", 20.0, 0.05),
            )
        ],
    )
    pi_envelope = calibration["qubits"]["Q01"]["pi"]
    c1 = sx.circuit_from_terms(0.22, 15.0, 1e-6)
    c2 = sx.circuit_from_terms(0.22, 15.0, 1e-6)
    cc = 2e-15
    circuit = {
        "structure_index": [1, 1],
        "capacitance": [
            [c1["capacitance"][0][0], -cc],
            [-cc, c2["capacitance"][0][0]],
        ],
        "inductance": [
            [c1["inductance"][0][0], 1e20],
            [1e20, c2["inductance"][0][0]],
        ],
        "resistance": [
            [c1["resistance"][0][0], 10000.0],
            [10000.0, c2["resistance"][0][0]],
        ],
        "flux": [[0.0, 0.0], [0.0, 0.0]],
        "trunc_ener_level": [3, 3],
        "junc_ratio": [[1.0, 1.0], [1.0, 1.0]],
    }
    program = "X Q01\nB Q01\nCZ G0102\nB Q01 Q02\nM Q01 Q02\n"
    result = run_qcis(
        program,
        calibration=calibration,
        circuit=circuit,
        frame="lab",
    )
    assert set(result.measurements) == {
        "measurement_Q01_Q02_00",
        "measurement_Q01_Q02_01",
        "measurement_Q01_Q02_10",
        "measurement_Q01_Q02_11",
    }
    assert result.time_points[-1] == pytest.approx(
        pi_envelope["duration_ns"] + 20.0
    )
    assert all(0.0 <= value <= 1.0 + 1e-9 for value in result.measurements.values())
    assert sum(result.measurements.values()) <= 1.0 + 1e-6
    assert result.populations is not None
    assert result.populations.sum() == pytest.approx(1.0, abs=1e-9)

    # Independent hand-built demo IR from the physical model (no engine truth).
    script = Path(__file__).resolve().parents[3] / "scripts" / "export_p96_qcis_fixtures.py"
    spec = importlib.util.spec_from_file_location("p96_qcis_export", script)
    assert spec is not None and spec.loader is not None
    p96 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p96)
    model = p96.TruncatedPhysicalModel(circuit, [3, 3])
    h_bare = model.hamiltonian()
    delta = 1e-4 * model.ej0[0, 0]
    ej_plus = model.ej0.copy()
    ej_plus[0, 0] += delta
    flux_operator = (model.hamiltonian(ej=ej_plus) - h_bare) / delta
    charge = model.embedded_charge(0)

    times = np.asarray(result.time_points)
    pulse_end = pi_envelope["duration_ns"]
    flux_start = pulse_end
    flux_end = pulse_end + 20.0
    omega = 2.0 * math.pi * device.f01.ghz
    peak = pi_envelope["peak_amp"]
    window = np.where(
        times < pulse_end - 1e-12,
        0.5 * (1.0 - np.cos(2.0 * math.pi * times / pulse_end)),
        0.0,
    )
    charge_samples = peak * window * np.cos(omega * times)
    flux_samples = np.where(
        (times >= flux_start - 1e-12) & (times < flux_end - 1e-12),
        2.0 * math.pi * 0.05,
        0.0,
    )

    ir = sx.Program()
    h_index = ir.literal_matrix(h_bare)
    charge_index = ir.literal_matrix(charge)
    flux_index = ir.literal_matrix(flux_operator)
    evolution = ir.evolve(
        static_hamiltonian_operand=h_index,
        drive_operands=[charge_index, flux_index],
        drive_samples=[charge_samples, flux_samples],
        time_points=times,
        initial_state=None,
    )
    for bits in ("00", "01", "10", "11"):
        projector = np.zeros((9, 9), dtype=complex)
        n0 = int(bits[0])
        n1 = int(bits[1])
        projector[n0 * 3 + n1, n0 * 3 + n1] = 1.0
        p_index = ir.literal_matrix(projector)
        expectation = ir.expectation(state=evolution, operator=p_index)
        ir.store(f"measurement_Q01_Q02_{bits}", expectation)
    engine_result = sx.Engine().run(ir.to_json())
    for bits in ("00", "01", "10", "11"):
        label = f"measurement_Q01_Q02_{bits}"
        value = engine_result.values[label]
        if isinstance(value, list):
            value = value[-1]
        actual = complex(value["re"], value["im"]) if isinstance(value, dict) else complex(value)
        assert result.measurements[label] == pytest.approx(float(actual.real), abs=2e-3)


def test_p132_lru_rst_syntax_builder_and_calibration():
    assert "LRU" in qcis.QCIS_GATES
    assert "RST" in qcis.QCIS_GATES
    assert "R" in qcis.QCIS_DEFERRED_OPCODES
    assert format_qcis(["LRU Q01", "RST Q02"]) == "LRU Q01\nRST Q02\n"
    assert QcisProgram().lru("Q01").rst("Q02").text() == "LRU Q01\nRST Q02\n"
    assert (
        QcisProgram().gate("LRU", "Q01").gate("RST", "Q02").text()
        == "LRU Q01\nRST Q02\n"
    )
    with pytest.raises(QcisFormatError):
        format_qcis(["LRU"])
    with pytest.raises(QcisFormatError):
        format_qcis(["LRU Q01 Q02"])
    with pytest.raises(QcisFormatError):
        format_qcis(["RST G01"])
    with pytest.raises(QcisFormatError):
        format_qcis(["R Q01"])
    with pytest.raises(QcisFormatError):
        QcisProgram().lru("G01")
    with pytest.raises(QcisFormatError):
        format_qcis(["M Q01", "LRU Q01"])

    resonator = {
        "levels": 3,
        "frequency_ghz": 6.9,
        "kappa_per_ns": 0.05,
        "coupling_ghz": 0.012,
    }
    lru = {
        "frequency_ghz": 1.2,
        "effective_coupling_ghz": 0.004,
        "duration_ns": 40.0,
        "padding_ns": 2.0,
        "shape": "erf_flat_top",
        "rise_ns": 4.0,
    }
    rst = {
        "f_lru": {
            "frequency_ghz": 1.2,
            "effective_coupling_ghz": 0.004,
            "duration_ns": 20.0,
            "padding_ns": 2.0,
            "shape": "erf_flat_top",
            "rise_ns": 2.0,
        },
        "e_rst": {
            "frequency_ghz": 0.8,
            "effective_coupling_ghz": 0.006,
            "duration_ns": 20.0,
            "padding_ns": 2.0,
            "shape": "erf_flat_top",
            "rise_ns": 2.0,
        },
    }
    device = make_device()
    calibration = build_calibration(
        device,
        resonators={"Q01": resonator},
        lru={"Q01": lru},
        rst={"Q01": rst},
    )
    assert calibration["qubits"]["Q01"]["resonator"] == resonator
    assert calibration["qubits"]["Q01"]["lru"]["duration_ns"] == pytest.approx(40.0)
    assert calibration["qubits"]["Q01"]["rst"]["e_rst"]["duration_ns"] == pytest.approx(20.0)
    with pytest.raises(ValueError, match="unknown qubit"):
        build_calibration(device, lru={"Q02": lru})

    missing = build_calibration(device)
    with pytest.raises(CircuitError) as exc:
        run_qcis("LRU Q01\n", calibration=missing)
    assert "line 1" in str(exc.value)
    assert 'missing calibration field "resonator"' in str(exc.value)


def test_p135_density_result_decoding():
    fixture = json.loads(
        (
            Path(__file__).resolve().parents[3]
            / "tests"
            / "fixtures"
            / "p134_reset_lowering.json"
        ).read_text(encoding="utf-8")
    )
    calibration = fixture["calibration"]
    result = run_qcis("RST Q01\nB Q01\nM Q01\n", calibration=calibration)
    assert result.evolution_key == "qcis_evolution"
    assert result.states is None
    assert result.final_state is None
    assert result.densities is not None
    assert result.final_density is not None
    assert result.densities.shape == (len(result.time_points), 9, 9)
    assert result.final_density.shape == (9, 9)
    np.testing.assert_allclose(
        result.final_density, result.final_density.conj().T, atol=1e-8
    )
    assert np.trace(result.final_density) == pytest.approx(1.0, abs=1e-8)
    np.testing.assert_allclose(
        result.populations, np.real(np.diag(result.final_density)), atol=1e-8
    )
    probabilities = result.measurements
    assert probabilities["measurement_Q01_0"] == pytest.approx(1.0, abs=1e-6)
    assert probabilities["measurement_Q01_1"] == pytest.approx(0.0, abs=1e-6)
    assert result.terminal_probabilities == probabilities
    for label in ("measurement_Q01_0", "measurement_Q01_1"):
        assert label in result.measurement_traces
        assert len(result.measurement_traces[label]) == len(result.time_points)
        assert result.measurement_traces[label][-1] == pytest.approx(
            probabilities[label], abs=1e-6
        )


def test_qcis_rejections_and_cli_errors():
    device = make_device()
    with pytest.raises(ValueError):
        run_qcis("X Q01\nM Q01\n", calibration=None, devices=None)
    with pytest.raises(ValueError):
        run_qcis("X Q01\nM Q01\n", devices=device, frame="fourier")
    with pytest.raises(CircuitError) as exc:
        run_qcis("RZ Q01\n", devices=device)
    assert "RZ" in str(exc.value)
    with pytest.raises(CircuitError) as exc:
        run_qcis("X Q01\nY Q01\n", devices=device)
    assert "overlap" in str(exc.value)
    with pytest.raises(CircuitError) as exc:
        run_qcis("M Q01\nX Q01\n", devices=device)
    assert "line 2" in str(exc.value)
    with pytest.raises(CircuitError) as exc:
        run_qcis(
            "CZ G0102\nB Q01 Q02\nM Q01 Q02\n",
            devices={"Q01": device, "Q02": device},
            calibration=build_calibration(
                {"Q01": device, "Q02": device},
                pi=make_envelope("square", 20.0, 0.5),
                pi_half=make_envelope("square", 20.0, 0.25),
            ),
        )
    assert "multi-qubit QCIS with CZ" in str(exc.value)
    with pytest.raises(CircuitError) as exc:
        run_qcis("X Q01\n", calibration={"qubits": {}})
    assert "input error" in str(exc.value)
    with pytest.raises(EngineNotFound):
        run_qcis("X Q01\n", devices=device, compiler="/nonexistent/suquc")
