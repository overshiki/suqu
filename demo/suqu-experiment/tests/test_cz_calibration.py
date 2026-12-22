"""Tests for the offline QCIS coupler CZ calibration/verification helper."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest

from suqu_experiment import (
    CzCalibrationPoint,
    build_cz_coupler_entry,
    circular_distance,
    extract_cz_metrics,
    measure_cz_pulse,
    select_cz_calibration_point,
    sweep_cz_calibration,
    verify_cz_calibration,
)
from suqu_experiment.suqu import compile_program

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests" / "fixtures" / "p118_flux_table.json"
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import calibrate_qcis_cz  # noqa: E402  (needs the path entry above)


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _fixture() -> tuple[dict, dict]:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return data["base_calibration"], data["coupled_circuit"]


def test_extract_cz_metrics_from_synthetic_final_states() -> None:
    nlevels = (3, 3)
    modes = (0, 1)
    phases = {"00": 0.15, "01": -0.25, "10": 0.45, "11": 1.10}
    # |01> also has 5% population in |20>, so max leakage is exactly 0.05.
    vector_01 = [0.0j] * 9
    vector_01[1] = math.sqrt(0.95) * complex(math.cos(phases["01"]), math.sin(phases["01"]))
    vector_01[6] = math.sqrt(0.05)
    states = {
        "00": [complex(math.cos(phases["00"]), math.sin(phases["00"]))]
        + [0.0j] * 8,
        "01": vector_01,
        "10": [
            0.0j,
            0.0j,
            0.0j,
            complex(math.cos(phases["10"]), math.sin(phases["10"])),
            0.0j,
            0.0j,
            0.0j,
            0.0j,
            0.0j,
        ],
        "11": [
            0.0j,
            0.0j,
            0.0j,
            0.0j,
            complex(math.cos(phases["11"]), math.sin(phases["11"])),
            0.0j,
            0.0j,
            0.0j,
            0.0j,
        ],
    }
    point = extract_cz_metrics(states, nlevels=nlevels, modes=modes)
    assert point.conditional_phase_rad == pytest.approx(
        _wrap(phases["11"] - phases["10"] - phases["01"] + phases["00"])
    )
    assert point.qubit_phases_rad == pytest.approx(
        (_wrap(phases["10"] - phases["00"]), _wrap(phases["01"] - phases["00"]))
    )
    assert point.leakage == pytest.approx(0.05)
    assert point.state_leakages[0] == pytest.approx(0.0)
    assert point.state_leakages[1] == pytest.approx(0.05)


def test_select_cz_calibration_point_prefers_target_and_leakage_limit() -> None:
    def point(peak, dur, phase, leak):
        return CzCalibrationPoint(
            peak_amp=peak,
            duration_ns=dur,
            conditional_phase_rad=phase,
            leakage=leak,
            qubit_phases_rad=(0.0, 0.0),
            state_phases_rad=(0.0, 0.0, 0.0, 0.0),
            diagonal_probabilities=(1.0, 1.0, 1.0, 1.0),
            state_leakages=(0.0, 0.0, 0.0, 0.0),
        )

    points = [
        point(0.1, 20.0, math.pi - 0.01, 0.08),
        point(0.2, 30.0, math.pi - 0.02, 0.01),
        point(0.3, 40.0, math.pi - 0.05, 0.005),
    ]
    assert select_cz_calibration_point(
        points, max_leakage=0.02
    ).peak_amp == pytest.approx(0.2)
    assert select_cz_calibration_point(points).peak_amp == pytest.approx(0.1)
    with pytest.raises(ValueError, match="leakage"):
        select_cz_calibration_point(points, max_leakage=0.001)
    with pytest.raises(ValueError, match="no CZ calibration points"):
        select_cz_calibration_point([])


def test_circular_distance_handles_wrap() -> None:
    assert circular_distance(math.pi - 0.01, -math.pi + 0.02) == pytest.approx(0.03)


def test_cz_sweep_emits_coupler_entry_and_residual_z_on_engine_fixture() -> None:
    calibration, circuit = _fixture()
    result = sweep_cz_calibration(
        "G0102",
        calibration,
        circuit,
        peak_amps=[0.04, 0.05],
        durations_ns=[20.0],
        max_leakage=0.01,
    )
    assert len(result.points) == 2
    for point in result.points:
        assert math.isfinite(point.conditional_phase_rad)
        assert 0.0 <= point.leakage <= 1.0
        assert all(math.isfinite(value) for value in point.qubit_phases_rad)
        assert point.to_dict()["conditional_phase_rad"] == point.conditional_phase_rad
    assert result.selected in result.points
    entry = result.coupler_entry
    assert entry["qubits"] == ["Q01", "Q02"]
    assert entry["target_mode"] == 0
    assert entry["flux"]["peak_amp"] == pytest.approx(result.selected.peak_amp)
    assert entry["flux"]["duration_ns"] == pytest.approx(
        result.selected.duration_ns
    )
    assert entry["flux"]["shape"] == "cosine"
    assert entry["flux"]["sigma"] == pytest.approx(5.0)
    assert entry["qubit_phases_rad"] == pytest.approx(
        list(result.selected.qubit_phases_rad)
    )

    updated = copy.deepcopy(calibration)
    updated["couplers"]["G0102"] = entry
    compiled = compile_program(
        "CZ G0102\nX2P Q01\nB Q01 Q02\nM Q01 Q02\n",
        format="qcis",
        target="qcis",
        calibration=updated,
        circuit=circuit,
    )
    # The entry is accepted by the strict compiler and emits virtual-Z metadata.
    assert compiled.ir["operations"]

    verified = verify_cz_calibration("G0102", updated, circuit)
    assert verified.peak_amp == pytest.approx(result.selected.peak_amp)
    assert verified.duration_ns == pytest.approx(result.selected.duration_ns)
    assert verified.conditional_phase_rad == pytest.approx(
        result.selected.conditional_phase_rad, abs=1e-12
    )
    assert verified.leakage == pytest.approx(result.selected.leakage, abs=1e-12)


def test_measure_cz_pulse_matches_verify_and_build_entry_is_stable() -> None:
    calibration, circuit = _fixture()
    measured = measure_cz_pulse("G0102", calibration, circuit)
    verified = verify_cz_calibration("G0102", calibration, circuit)
    assert measured == verified
    entry = build_cz_coupler_entry("G0102", calibration, measured)
    assert entry["qubit_phases_rad"] == pytest.approx(
        list(measured.qubit_phases_rad)
    )
    assert entry["flux"]["peak_amp"] == pytest.approx(measured.peak_amp)
    assert entry["flux"]["duration_ns"] == pytest.approx(measured.duration_ns)


def test_calibrate_qcis_cz_script_writes_sweep_and_verify_reports(
    tmp_path: Path,
) -> None:
    calibration, circuit = _fixture()
    calibration_path = tmp_path / "calibration.json"
    circuit_path = tmp_path / "circuit.json"
    calibration_path.write_text(json.dumps(calibration), encoding="utf-8")
    circuit_path.write_text(json.dumps(circuit), encoding="utf-8")
    sweep_output = tmp_path / "sweep.json"
    sweep = calibrate_qcis_cz.main(
        [
            "--calibration",
            str(calibration_path),
            "--circuit",
            str(circuit_path),
            "--coupler",
            "G0102",
            "--peak-amps",
            "0.04,0.05",
            "--durations-ns",
            "20",
            "--max-leakage",
            "0.01",
            "--output",
            str(sweep_output),
        ]
    )
    assert sweep["mode"] == "sweep"
    report = json.loads(sweep_output.read_text(encoding="utf-8"))
    assert report["coupler_entry"]["qubit_phases_rad"] == pytest.approx(
        list(report["selected"]["qubit_phases_rad"])
    )
    assert "no Zuchongzhi" in report["note"]
    assert "user-supplied calibration inputs" in report["note"]

    verify_output = tmp_path / "verify.json"
    verify = calibrate_qcis_cz.main(
        [
            "--calibration",
            str(calibration_path),
            "--circuit",
            str(circuit_path),
            "--coupler",
            "G0102",
            "--output",
            str(verify_output),
        ]
    )
    assert verify["mode"] == "verify"
    report = json.loads(verify_output.read_text(encoding="utf-8"))
    assert report["point"]["peak_amp"] == pytest.approx(0.05)
