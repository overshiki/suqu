from __future__ import annotations

import json
from pathlib import Path

import pytest

from suqu_experiment.suqu import compile_program
from suqu_experiment.zuchongzhi.fig2 import (
    Fig2Profile,
    calibration_for_point,
)

PROFILE_PATH = (
    Path(__file__).resolve().parents[1] / "profiles" / "zuchongzhi_fig2_paper.json"
)
FIXTURE_PATH = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "p142_zuchongzhi_fig2.json"
)


def load_profile() -> Fig2Profile:
    return Fig2Profile.load(PROFILE_PATH)


def evolve_time_points(program_text: str, calibration: dict) -> list[float]:
    compiled = compile_program(
        program_text,
        format="qcis",
        target="qcis",
        calibration=calibration,
    )
    time_points = [
        operation["time_points"]
        for operation in compiled.ir["operations"]
        if operation.get("time_points")
    ]
    assert len(time_points) == 1
    return time_points[0]


def test_paper_profile_schema_roundtrips() -> None:
    profile = load_profile()
    raw = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    assert Fig2Profile.from_json(raw) == profile
    assert Fig2Profile.from_json(profile.to_json()) == profile
    assert profile.to_json_text() == PROFILE_PATH.read_text(encoding="utf-8")
    assert profile.ancilla_f_lru is not None

    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    fixture_profile = Fig2Profile.from_json(fixture["profile"])
    assert fixture_profile.to_json() == fixture["profile"]
    with pytest.raises(ValueError, match="unknown key"):
        Fig2Profile.from_json({**raw, "chip_constant": 1.0})


def test_paper_profile_uses_paper_parameters_and_grid_resolution() -> None:
    profile = load_profile()
    assert profile.transmon.f01_ghz == pytest.approx(5.0)
    assert profile.transmon.anharmonicity_ghz == pytest.approx(-0.25)
    assert profile.flux_bias_phi0 == pytest.approx(0.125)

    assert profile.f_lru.shape == "erf_flat_top"
    assert profile.f_lru.rise_ns == pytest.approx(16.0)
    assert profile.f_lru.padding_ns == pytest.approx(24.0)
    assert (
        profile.f_lru.duration_ns - 2.0 * profile.f_lru.padding_ns
    ) == pytest.approx(496.0)

    ancilla = profile.ancilla_f_lru
    assert ancilla is not None
    for descriptor in (ancilla, profile.e_rst):
        assert descriptor.shape == "erf_flat_top"
        assert descriptor.rise_ns == pytest.approx(4.0)
        assert (
            descriptor.duration_ns - 2.0 * descriptor.padding_ns
        ) == pytest.approx(44.0)
    assert ancilla.duration_ns + profile.e_rst.duration_ns == pytest.approx(96.0)

    for panel in (profile.panel_a, profile.panel_b):
        for grid in (
            panel.coarse_frequencies_ghz,
            panel.coarse_amplitudes_phi0,
            panel.fine_amplitudes_phi0,
        ):
            assert grid.count == 41
            values = grid.values()
            assert len(values) == 41
            assert all(value > 0.0 for value in values)
            if grid is panel.fine_amplitudes_phi0 or grid is panel.coarse_amplitudes_phi0:
                assert min(values) <= 0.034 <= max(values)

    assert profile.panel_a.coarse_frequencies_ghz.start == pytest.approx(1.75)
    assert profile.panel_a.coarse_frequencies_ghz.stop == pytest.approx(1.85)
    assert profile.panel_b.coarse_frequencies_ghz.start == pytest.approx(1.47)
    assert profile.panel_b.coarse_frequencies_ghz.stop == pytest.approx(1.68)
    assert profile.panel_a.coarse_amplitudes_phi0.start == pytest.approx(0.001)
    assert profile.panel_a.coarse_amplitudes_phi0.stop == pytest.approx(0.061)
    assert profile.panel_a.coarse_amplitudes_phi0.values()[22] == pytest.approx(0.034)


def test_paper_profile_compiles_to_paper_pulse_durations() -> None:
    profile = load_profile()
    calibration = calibration_for_point(
        profile,
        "a",
        frequency_ghz=1.80,
        modulation_amplitude_phi0=0.034,
    )
    assert calibration["qubits"]["Q01"]["lru"]["duration_ns"] == pytest.approx(544.0)
    assert calibration["qubits"]["Q01"]["rst"]["f_lru"]["duration_ns"] == pytest.approx(
        48.0
    )
    assert calibration["qubits"]["Q01"]["rst"]["e_rst"]["duration_ns"] == pytest.approx(
        48.0
    )

    lru_points = evolve_time_points("LRU Q01\n", calibration)
    assert lru_points[0] == pytest.approx(0.0)
    assert lru_points[-1] == pytest.approx(544.0)

    erst_points = evolve_time_points("ERST Q01\n", calibration)
    assert erst_points[0] == pytest.approx(0.0)
    assert erst_points[-1] == pytest.approx(48.0)

    rst_points = evolve_time_points("RST Q01\n", calibration)
    assert rst_points[0] == pytest.approx(0.0)
    assert rst_points[-1] == pytest.approx(96.0)
