"""P142: Zuchongzhi Fig. 2 f-LRU / e-RST experiment library."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from suqu_experiment.suqu import compile_program
from suqu_experiment.zuchongzhi.fig2 import (
    PANEL_E_RST,
    PANEL_F_LRU,
    Fig2Profile,
    LevelPopulations,
    basis_index,
    calibration_for_point,
    coarse_axes,
    coarse_points,
    extract_resonances,
    find_resonance,
    fine_sweep_points,
    fit_ac_stark,
    level_populations,
    make_sweep_point,
    normalise_panel,
    panel_signal,
    prepare_initial_state,
    program_text,
    run_point,
)

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "p142_zuchongzhi_fig2.json"
)


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text())


def _profile(fixture: dict) -> Fig2Profile:
    return Fig2Profile.from_json(fixture["profile"])


def _density(value: list[list[dict]]) -> np.ndarray:
    return np.asarray(
        [[complex(cell["re"], cell["im"]) for cell in row] for row in value],
        dtype=complex,
    )


def test_profile_json_roundtrip_and_fixture_provenance() -> None:
    fixture = _fixture()
    assert fixture["schema"] == "suqu.p142_zuchongzhi_fig2.v1"
    assert float(fixture["tolerance"]) > 0.0
    assert fixture["provenance"]["reference_class"] == "independent_numpy_scipy"
    assert fixture["provenance"]["uses_engine_output_as_reference"] is False
    profile = _profile(fixture)
    assert profile.to_json() == fixture["profile"]
    assert profile.to_json_text().strip().startswith("{")
    assert profile.qubit == "Q01"
    assert profile.resonator.levels == 2


def test_profile_rejects_malformed_or_unsafe_inputs() -> None:
    base = _fixture()["profile"]

    def reject(mutator, needle: str) -> None:
        document = copy.deepcopy(base)
        mutator(document)
        with pytest.raises(ValueError) as info:
            Fig2Profile.from_json(document)
        assert needle in str(info.value)

    reject(lambda d: d.__setitem__("extra", 1), "unknown key")
    reject(lambda d: d.pop("resonator"), "missing required key")
    reject(lambda d: d["transmon"].__setitem__("ec_ghz", 0.0), "must be positive")
    reject(lambda d: d["transmon"].__setitem__("anharmonicity_ghz", 0.0), "non-zero")
    reject(lambda d: d["resonator"].__setitem__("levels", 1), "at least 2")
    reject(lambda d: d["resonator"].__setitem__("kappa_per_ns", -1.0), "must be positive")
    reject(lambda d: d["resonator"].__setitem__("levels", 2.0), "must be an integer")
    reject(lambda d: d.__setitem__("qubit", "G01"), "Q<digits>")
    reject(lambda d: d["f_lru"].__setitem__("shape", "cosine"), "erf_flat_top")
    reject(lambda d: d["f_lru"].__setitem__("padding_ns", 0.3), "2*padding_ns")
    reject(lambda d: d["f_lru"].__setitem__("padding_ns", -0.01), "non-negative")
    reject(lambda d: d["f_lru"].__setitem__("points", [[0.0, 1.0]]), "at least two")
    reject(
        lambda d: d["f_lru"].__setitem__("points", [[0.0, 1.0], [0.3, 1.0]]),
        "must end at active duration",
    )
    reject(
        lambda d: d["f_lru"].__setitem__("points", [[0.0, 1.0], [0.4, 1.0], [0.4, 0.5]]),
        "strictly increasing",
    )
    reject(
        lambda d: d["f_lru"].__setitem__("points", [[0.0, float("nan")], [0.4, 1.0]]),
        "must be finite",
    )
    reject(lambda d: d["pi"].__setitem__("shape", "table"), "shape must be one of")
    reject(lambda d: d["pi"].__setitem__("duration_ns", -1.0), "must be positive")
    reject(
        lambda d: d["panel_a"]["coarse_frequencies_ghz"].__setitem__("count", 0),
        "at least 1",
    )
    reject(
        lambda d: d["panel_a"]["coarse_frequencies_ghz"].__setitem__("start", 2.0),
        "stop must be >=",
    )
    reject(
        lambda d: d["panel_a"]["coarse_frequencies_ghz"].update(
            {"start": 1.5, "stop": 1.6, "count": 1}
        ),
        "count == 1",
    )
    reject(
        lambda d: d["panel_a"]["coarse_amplitudes_phi0"].__setitem__("start", 0.0),
        "must be positive",
    )
    reject(lambda d: d.__setitem__("flux_bias_phi0", 0.5), "Josephson node")
    reject(
        lambda d: d["panel_a"]["coarse_amplitudes_phi0"].update(
            {"start": 0.40, "stop": 0.42, "count": 2}
        ),
        "Josephson node",
    )
    reject(lambda d: d["transmon"].__setitem__("ec_ghz", True), "finite number")

    def erf_document(**overrides: object) -> dict:
        document = copy.deepcopy(base)
        descriptor = {
            "frequency_ghz": 1.57,
            "effective_coupling_ghz": 0.03,
            "duration_ns": 0.5,
            "padding_ns": 0.05,
            "shape": "erf_flat_top",
            "rise_ns": 0.05,
        }
        descriptor.update(overrides)
        document["e_rst"] = descriptor
        return document

    good = Fig2Profile.from_json(erf_document())
    assert good.e_rst.to_descriptor()["shape"] == "erf_flat_top"
    assert good.e_rst.to_descriptor()["rise_ns"] == 0.05
    with pytest.raises(ValueError, match="missing required key"):
        Fig2Profile.from_json(
            {
                **erf_document(),
                "e_rst": {
                    key: value
                    for key, value in erf_document()["e_rst"].items()
                    if key != "rise_ns"
                },
            }
        )
    with pytest.raises(ValueError, match="2\\*rise_ns"):
        Fig2Profile.from_json(erf_document(rise_ns=0.25))
    with pytest.raises(ValueError, match="only valid for shape 'table'"):
        Fig2Profile.from_json(erf_document(points=[[0.0, 1.0], [0.4, 1.0]]))
    reject(
        lambda d: d["f_lru"].__setitem__("rise_ns", 0.05),
        "only valid for shape 'erf_flat_top'",
    )
    with pytest.raises(ValueError, match="missing required key"):
        missing_points = copy.deepcopy(base)
        missing_points["f_lru"].pop("points")
        Fig2Profile.from_json(missing_points)


def test_panel_aliases_and_calibration_matches_independent_reference() -> None:
    fixture = _fixture()
    profile = _profile(fixture)
    assert normalise_panel("a") == PANEL_F_LRU
    assert normalise_panel("LRU") == PANEL_F_LRU
    assert normalise_panel("B") == PANEL_E_RST
    assert normalise_panel("e_rst") == PANEL_E_RST
    with pytest.raises(ValueError, match="panel must be one of"):
        normalise_panel("c")

    for key, panel in (
        ("panel_a_reference", PANEL_F_LRU),
        ("panel_b_reference", PANEL_E_RST),
    ):
        reference = fixture[key]
        point = reference["point"]
        calibration = calibration_for_point(
            profile,
            panel,
            frequency_ghz=point["frequency_ghz"],
            modulation_amplitude_phi0=point["modulation_amplitude_phi0"],
        )
        assert calibration == reference["calibration"]
    assert program_text(profile, PANEL_F_LRU) == "LRU Q01\n"
    assert program_text(profile, PANEL_E_RST) == "ERST Q01\n"


def test_sweep_point_construction_and_grids() -> None:
    fixture = _fixture()
    profile = _profile(fixture)
    for key, panel in (
        ("panel_a_reference", PANEL_F_LRU),
        ("panel_b_reference", PANEL_E_RST),
    ):
        reference = fixture[key]
        point = make_sweep_point(
            profile,
            panel,
            frequency_ghz=reference["point"]["frequency_ghz"],
            modulation_amplitude_phi0=reference["point"]["modulation_amplitude_phi0"],
        )
        assert point.panel == reference["point"]["panel"]
        assert point.pulse == reference["point"]["pulse"]
        assert point.qcis == reference["point"]["qcis"]
        assert point.frequency_ghz == reference["point"]["frequency_ghz"]
        assert (
            point.modulation_amplitude_phi0
            == reference["point"]["modulation_amplitude_phi0"]
        )

    frequencies, amplitudes = coarse_axes(profile, PANEL_F_LRU)
    np.testing.assert_allclose(frequencies, [1.5, 1.6, 1.7])
    np.testing.assert_allclose(amplitudes, [0.08, 0.10, 0.12])
    points = coarse_points(profile, PANEL_F_LRU)
    assert len(points) == 9
    assert (points[0].frequency_ghz, points[0].modulation_amplitude_phi0) == (1.5, 0.08)
    assert (points[1].frequency_ghz, points[1].modulation_amplitude_phi0) == (1.6, 0.08)
    assert (points[-1].frequency_ghz, points[-1].modulation_amplitude_phi0) == (1.7, 0.12)
    assert all(point.pulse == "LRU" for point in points)

    with pytest.raises(ValueError, match="must be positive"):
        make_sweep_point(
            profile,
            PANEL_F_LRU,
            frequency_ghz=0.0,
            modulation_amplitude_phi0=0.09,
        )
    with pytest.raises(ValueError, match="Josephson node"):
        make_sweep_point(
            profile,
            PANEL_F_LRU,
            frequency_ghz=1.6,
            modulation_amplitude_phi0=0.45,
        )


def test_basis_index_populations_and_initial_state_patch() -> None:
    fixture = _fixture()
    profile = _profile(fixture)
    reference = fixture["panel_a_reference"]
    levels = int(reference["levels"])
    assert basis_index(0, levels) == reference["initial_g0_index"]
    assert basis_index(1, levels) == reference["initial_e0_index"]
    assert basis_index(2, levels) == reference["initial_index"]
    with pytest.raises(ValueError, match="qutrit level"):
        basis_index(3, levels)
    with pytest.raises(ValueError, match="resonator_levels"):
        basis_index(0, 1)

    density = _density(reference["final_density"])
    populations = level_populations(density, levels)
    assert populations.as_dict() == pytest.approx(reference["populations"])
    assert populations.total == pytest.approx(1.0, abs=1.0e-9)
    assert panel_signal(PANEL_F_LRU, populations) == pytest.approx(
        reference["populations"]["p_f"]
    )
    assert panel_signal(PANEL_E_RST, populations) == pytest.approx(
        reference["populations"]["p_e"]
    )
    with pytest.raises(ValueError, match="shape"):
        level_populations(np.eye(4), levels)
    with pytest.raises(ValueError, match="non-finite"):
        bad = np.eye(6, dtype=complex)
        bad[0, 0] = complex(float("nan"), 0.0)
        level_populations(bad, levels)

    for level, names in ((0, "g"), (1, "e"), (2, "f")):
        basis = np.zeros((3 * levels, 3 * levels), dtype=complex)
        index = basis_index(level, levels)
        basis[index, index] = 1.0
        values = level_populations(basis, levels)
        assert values.as_dict() == {
            "p_g": 0.0 if names != "g" else 1.0,
            "p_e": 0.0 if names != "e" else 1.0,
            "p_f": 0.0 if names != "f" else 1.0,
        }

    calibration = calibration_for_point(
        profile,
        PANEL_F_LRU,
        frequency_ghz=reference["point"]["frequency_ghz"],
        modulation_amplitude_phi0=reference["point"]["modulation_amplitude_phi0"],
    )
    compiled = compile_program(
        reference["point"]["qcis"], format="qcis", target="qcis", calibration=calibration
    )
    patched = prepare_initial_state(compiled, resonator_levels=levels, level=2)
    evolve = [op for op in patched["operations"] if op.get("op") == "evolve"][0]
    assert evolve["initial_state"] == [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    assert evolve["initial_state_operand"] is None
    original_evolve = [op for op in compiled.ir["operations"] if op.get("op") == "evolve"][0]
    assert original_evolve["initial_state"] == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    raw_document = copy.deepcopy(compiled.ir)
    raw_patched = prepare_initial_state(raw_document, resonator_levels=levels, level=1)
    raw_evolve = [op for op in raw_patched["operations"] if op.get("op") == "evolve"][0]
    assert raw_evolve["initial_state"] == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    assert raw_document["operations"][0]["initial_state"] == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    with pytest.raises(ValueError, match="does not match"):
        prepare_initial_state(compiled, resonator_levels=3, level=2)
    with pytest.raises(ValueError, match="expected exactly one evolve"):
        prepare_initial_state({"operations": []}, resonator_levels=levels, level=2)


@pytest.mark.parametrize(
    ("fixture_key", "panel"),
    [("panel_a_reference", PANEL_F_LRU), ("panel_b_reference", PANEL_E_RST)],
)
def test_run_point_matches_independent_lindblad_reference(
    fixture_key: str, panel: str
) -> None:
    fixture = _fixture()
    profile = _profile(fixture)
    reference = fixture[fixture_key]
    point = reference["point"]
    outcome = run_point(
        profile,
        panel,
        frequency_ghz=point["frequency_ghz"],
        modulation_amplitude_phi0=point["modulation_amplitude_phi0"],
    )
    expected = _density(reference["final_density"])
    assert outcome.point.qcis == point["qcis"]
    assert outcome.initial_level == reference["initial_level"]
    assert outcome.final_density.shape == expected.shape
    np.testing.assert_allclose(
        outcome.final_density,
        expected,
        atol=float(fixture["tolerance"]),
        rtol=0.0,
    )
    assert outcome.populations.as_dict() == pytest.approx(
        reference["populations"], abs=float(fixture["tolerance"])
    )
    assert outcome.populations.total == pytest.approx(1.0, abs=1.0e-9)
    assert outcome.signal == pytest.approx(
        reference["signal"], abs=float(fixture["tolerance"])
    )
    assert len(outcome.time_points) == len(reference["time_points"])
    np.testing.assert_allclose(
        np.asarray(outcome.time_points),
        np.asarray(reference["time_points"]),
        atol=1.0e-9,
        rtol=0.0,
    )


def test_run_point_explicit_initial_level_override() -> None:
    fixture = _fixture()
    profile = _profile(fixture)
    reference = fixture["panel_b_reference"]
    outcome = run_point(
        profile,
        PANEL_E_RST,
        frequency_ghz=reference["point"]["frequency_ghz"],
        modulation_amplitude_phi0=reference["point"]["modulation_amplitude_phi0"],
        initial_level=0,
    )
    assert outcome.initial_level == 0
    assert outcome.populations.total == pytest.approx(1.0, abs=1.0e-9)
    with pytest.raises(ValueError, match="qutrit level"):
        run_point(
            profile,
            PANEL_E_RST,
            frequency_ghz=reference["point"]["frequency_ghz"],
            modulation_amplitude_phi0=reference["point"]["modulation_amplitude_phi0"],
            initial_level=3,
        )


def test_resonance_extraction_cases_and_rejections() -> None:
    fixture = _fixture()
    for case in fixture["resonance_cases"]:
        estimate = find_resonance(
            case["frequencies_ghz"], case["signals"], tie_tol=case["tie_tol"]
        )
        expected = case["expected"]
        assert estimate.frequency_ghz == expected["frequency_ghz"]
        assert estimate.index == expected["index"]
        assert estimate.min_signal == expected["min_signal"]
        assert estimate.out_of_window == expected["out_of_window"]
        assert estimate.ambiguous == expected["ambiguous"]
        assert list(estimate.tied_indices) == expected["tied_indices"]

    with pytest.raises(ValueError, match="same length"):
        find_resonance([1.0, 1.1], [0.2])
    with pytest.raises(ValueError, match="strictly increasing"):
        find_resonance([1.1, 1.0], [0.2, 0.1])
    with pytest.raises(ValueError, match="must not be empty"):
        find_resonance([], [])
    with pytest.raises(ValueError, match="non-negative"):
        find_resonance([1.0], [0.2], tie_tol=-1.0)
    with pytest.raises(ValueError, match="finite"):
        find_resonance([1.0], [float("nan")])

    frequencies = [1.0, 1.1, 1.2, 1.3]
    amplitudes = [0.08, 0.12]
    signals = np.asarray(
        [[0.9, 0.4, 0.2, 0.7], [0.8, 0.5, 0.3, 0.1]], dtype=float
    )
    estimates = extract_resonances(frequencies, amplitudes, signals)
    assert [estimate.frequency_ghz for estimate in estimates] == [1.2, 1.3]
    assert [estimate.out_of_window for estimate in estimates] == [False, True]
    with pytest.raises(ValueError, match="signals must have shape"):
        extract_resonances(frequencies, amplitudes, signals[:, :3])
    bad = signals.copy()
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        extract_resonances(frequencies, amplitudes, bad)
    with pytest.raises(ValueError, match="must not be empty"):
        extract_resonances(frequencies, [], np.zeros((0, len(frequencies))))


def test_ac_stark_fit_and_fine_sweep() -> None:
    fixture = _fixture()
    profile = _profile(fixture)
    case = fixture["fit_case"]
    fit = fit_ac_stark(case["amplitudes_phi0"], case["resonance_frequencies_ghz"])
    expected = case["expected"]
    assert fit.omega0_ghz == pytest.approx(expected["omega0_ghz"], abs=1.0e-12)
    assert fit.c_ghz_per_phi0_sq == pytest.approx(
        expected["c_ghz_per_phi0_sq"], abs=1.0e-12
    )
    np.testing.assert_allclose(
        fit.fitted_frequencies_ghz, expected["fitted_frequencies_ghz"], atol=1.0e-12
    )
    np.testing.assert_allclose(
        fit.residuals_ghz, expected["residuals_ghz"], atol=1.0e-12
    )
    assert fit.rms_residual_ghz == pytest.approx(expected["rms_residual_ghz"], abs=1.0e-12)
    assert fit.frequency_at(0.1) == pytest.approx(
        fit.omega0_ghz + fit.c_ghz_per_phi0_sq * 0.1 * 0.1
    )

    fine_points = fine_sweep_points(profile, PANEL_F_LRU, fit)
    fine_amplitudes = profile.panel_a.fine_amplitudes_phi0.values()
    assert len(fine_points) == len(fine_amplitudes)
    for point, amplitude in zip(fine_points, fine_amplitudes):
        assert point.modulation_amplitude_phi0 == amplitude
        assert point.frequency_ghz == pytest.approx(
            fit.omega0_ghz + fit.c_ghz_per_phi0_sq * amplitude * amplitude
        )
        assert point.pulse == "LRU"

    with pytest.raises(ValueError, match="same length"):
        fit_ac_stark([0.1, 0.2], [4.0])
    with pytest.raises(ValueError, match="at least two resonance points"):
        fit_ac_stark([0.1], [4.0])
    with pytest.raises(ValueError, match="two distinct amplitudes"):
        fit_ac_stark([0.1, 0.1], [4.0, 4.1])
    with pytest.raises(ValueError, match="must be positive"):
        fit_ac_stark([0.1, -0.2], [4.0, 4.1])
    with pytest.raises(ValueError, match="finite number"):
        fit_ac_stark([0.1, 0.2], [4.0, "bad"])
