"""Rabi experiment tests.

The load-bearing checks are analytic:

* on an ideal two-level device the population must follow ``sin^2(0.5*A*T)``
  (the engine integrates ``dpsi/dt = -i H psi`` with no 2*pi, and the rotating
  frame maps a drive sample ``A`` to a half-amplitude coupling);
* the rotating and lab frames must recover the *same* Rabi frequency, which is
  what justifies the rotating frame as the default (it needs ~100x fewer
  samples for the same accuracy).
"""

from __future__ import annotations

import numpy as np
import pytest

import suqu_experiment as sx


def test_two_level_rabi_matches_analytic(two_level: sx.TwoLevel) -> None:
    duration = 100.0
    amplitudes = np.linspace(0.01, 0.30, 20)
    result = sx.Rabi(two_level, amplitudes=amplitudes, duration=duration).run()

    expected = np.sin(0.5 * amplitudes * duration) ** 2
    np.testing.assert_allclose(result.populations[:, 1], expected, atol=1e-10)

    # A pure two-level device has nowhere to leak.
    np.testing.assert_allclose(result.populations.sum(axis=1), 1.0, atol=1e-10)
    assert result.populations.shape == (amplitudes.size, 2)


def test_two_level_pi_pulse_reaches_ground_to_excited(two_level: sx.TwoLevel) -> None:
    """A*T = pi gives sin^2(pi/2) = 1: a full population inversion."""
    result = sx.Rabi(two_level, amplitudes=[np.pi / 20.0], duration=20.0).run()
    assert result.populations[0, 1] == pytest.approx(1.0, abs=1e-10)


def test_rabi_compiles_to_a_single_evolve_program(two_level: sx.TwoLevel) -> None:
    """One experiment case must become exactly one ``evolve`` op."""
    experiment = sx.Rabi(two_level, amplitudes=[np.pi / 20.0], duration=20.0)
    cases = experiment._cases()
    program, evolve_indices, _ = experiment._build_program(cases)

    ops = [op["op"] for op in program.operations]
    assert ops.count("evolve") == 1
    assert len(evolve_indices) == 1

    evolve = program.operations[evolve_indices[0]]
    # The drive is a sampled waveform, not an expression: one sample per point.
    # A phased pulse needs *two* Hermitian quadratures (I and Q), so the
    # invariant is "one series per drive operand", each as long as the grid.
    assert len(evolve["drive_samples"]) == len(evolve["drive_operands"])
    for series in evolve["drive_samples"]:
        assert len(series) == len(evolve["time_points"])
    assert evolve["static_hamiltonian_operand"] is not None


@pytest.mark.parametrize("duration", [10.0, 20.0, 50.0, 100.0, 200.0])
def test_pi_pulse_inverts_for_any_duration(two_level: sx.TwoLevel, duration: float) -> None:
    """``A = pi/T`` inverts the qubit regardless of pulse length."""
    result = sx.Rabi(two_level, amplitudes=[np.pi / duration], duration=duration).run()
    assert result.populations[0, 1] == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("duration", [10.0, 20.0, 100.0])
def test_half_pi_pulse_gives_an_equal_superposition(two_level: sx.TwoLevel, duration: float) -> None:
    result = sx.Rabi(two_level, amplitudes=[np.pi / (2.0 * duration)], duration=duration).run()
    assert result.populations[0, 1] == pytest.approx(0.5, abs=1e-10)


def test_pi_pulse_lands_on_excited_state_through_raw_ir(two_level: sx.TwoLevel) -> None:
    """Run the compiled program directly, bypassing the experiment wrapper."""
    from suqu_experiment.ir import decode_complex
    from suqu_experiment.run import Engine

    experiment = sx.Rabi(two_level, amplitudes=[np.pi / 20.0], duration=20.0)
    program, evolve_indices, _ = experiment._build_program(experiment._cases())
    program.store("trace", evolve_indices[0])

    trace = Engine().run(program).values["trace"]
    final = [decode_complex(amplitude) for amplitude in trace["states"][-1]]
    assert abs(final[1]) ** 2 == pytest.approx(1.0, abs=1e-10)
    assert abs(final[0]) ** 2 == pytest.approx(0.0, abs=1e-10)


def test_two_level_half_pi_pulse_is_superposition(two_level: sx.TwoLevel) -> None:
    result = sx.Rabi(two_level, amplitudes=[np.pi / 40.0], duration=20.0).run()
    assert result.populations[0, 1] == pytest.approx(0.5, abs=1e-10)


def test_rabi_recovers_analytic_frequency(two_level: sx.TwoLevel) -> None:
    """P1 = sin^2(A*T/2) has period 2*pi/T in the swept amplitude."""
    duration = 100.0
    amplitudes = np.linspace(0.01, 0.60, 60)
    result = sx.Rabi(two_level, amplitudes=amplitudes, duration=duration).run()

    fit = result.fit(1)
    expected_period = 2.0 * np.pi / duration
    assert fit["period"] == pytest.approx(expected_period, rel=5e-3)
    # sin^2 spans 0..1, so a perfect fit has amplitude and offset both 1/2 in
    # magnitude (the sine may fit with a negative amplitude and shifted phase).
    assert abs(fit["amplitude"]) == pytest.approx(0.5, abs=5e-3)
    assert fit["offset"] == pytest.approx(0.5, abs=5e-3)
    assert fit["r_squared"] > 0.999


def test_rotating_and_lab_frames_agree() -> None:
    """The frame must not change physics, only the sampling cost.

    A high qubit frequency needs a very dense lab-frame carrier (the engine
    linearly interpolates samples), so this uses 0.5 GHz where dt = 0.01 ns
    resolves the carrier well. Rotating frame: ~200 points; lab: ~4000.
    """
    slow = sx.TwoLevel(frequency=sx.ghz(0.5))
    duration = 40.0
    amplitudes = np.linspace(0.01, 0.25, 12)
    rotating = sx.Rabi(slow, amplitudes=amplitudes, duration=duration).run()
    lab = sx.Rabi(slow, amplitudes=amplitudes, duration=duration, frame="lab",
                  dt=0.01).run()

    np.testing.assert_allclose(
        rotating.populations[:, 1], lab.populations[:, 1], atol=5e-3
    )
    assert rotating.time_points.size * 10 < lab.time_points.size


def test_transmon_rabi_oscillates_and_leaks(transmon: sx.Transmon) -> None:
    result = sx.Rabi(transmon, amplitudes=np.linspace(0.01, 0.20, 20), duration=100.0).run()

    excited = result.populations[:, 1]
    assert excited.max() > 0.8, "should reach a substantial excited population"
    assert excited.min() < 0.2, "should return toward the ground state"
    # A transmon has a third level, so leakage is physical and non-zero here.
    assert result.populations[:, 2].max() > 1e-3
    np.testing.assert_allclose(result.populations.sum(axis=1), 1.0, atol=1e-9)


def test_rabi_accepts_units_objects(transmon: sx.Transmon) -> None:
    result = sx.Rabi(
        transmon, amplitudes=[0.05, 0.10], duration=sx.ns(100.0)
    ).run()
    assert result.populations.shape == (2, 3)


def test_sweep_must_be_non_empty(two_level: sx.TwoLevel) -> None:
    with pytest.raises(ValueError):
        sx.Rabi(two_level, amplitudes=[], duration=10.0)


def test_result_metadata_records_binaries(two_level: sx.TwoLevel) -> None:
    result = sx.Rabi(two_level, amplitudes=[0.05], duration=100.0).run()
    assert result.meta["frame"] == "rotating"
    assert result.meta["levels"] == 2
    assert result.meta["dt"] > 0
    assert "engine" in result.meta
    assert result.meta["elapsed_s"] >= 0.0


# --------------------------------------------------------------------------
# 3-level transmon: synthesised carrier, envelope shape, analytic period.
# --------------------------------------------------------------------------
def _effective_amplitude(transmon: sx.Transmon, shape: str, duration: float,
                         sigma: float | None) -> float:
    """Mean of the baseband envelope over the pulse window.

    A constant/square pulse has mean 1, so its effective amplitude is the peak.
    A gaussian spends most of its window near zero, so the Rabi rate is driven
    by the *average* envelope, not the peak.
    """
    env = sx.Envelope(shape, duration, amplitude=1.0, sigma=sigma)
    t = np.linspace(0.0, duration, 20001)
    return float(np.trapezoid(env._baseband(t), t) / duration)


@pytest.mark.parametrize("shape", ["constant", "square"])
def test_three_level_rabi_period_matches_analytic(transmon: sx.Transmon, shape: str) -> None:
    """P(|1>) = sin^2(A|c01|T/2), so the period in A is 2*pi/(|c01|T)."""
    duration = 200.0
    c01 = abs(transmon.drive_operator_eigenbasis()[0, 1])
    amplitudes = np.linspace(0.005, 0.10, 60)
    result = sx.Rabi(transmon, amplitudes=amplitudes, duration=duration,
                     envelope=shape).run()
    fit = result.fit(1)
    analytic = 2.0 * np.pi / (c01 * duration)
    assert fit["r_squared"] > 0.999
    assert fit["period"] == pytest.approx(analytic, rel=5e-3)


def test_three_level_gaussian_rabi_matches_effective_amplitude(transmon: sx.Transmon) -> None:
    """A gaussian drives at its mean envelope value, not its peak."""
    duration = 200.0
    sigma = duration / 6.0
    c01 = abs(transmon.drive_operator_eigenbasis()[0, 1])
    mean = _effective_amplitude(transmon, "gaussian", duration, sigma)
    amplitudes = np.linspace(0.02, 0.6, 60)
    result = sx.Rabi(transmon, amplitudes=amplitudes, duration=duration,
                     envelope="gaussian", sigma=sigma).run()
    fit = result.fit(1)
    analytic = 2.0 * np.pi / (c01 * duration * mean)
    assert fit["r_squared"] > 0.999
    # 1% covers the transient the gaussian ramp adds on top of the mean-rate law.
    assert fit["period"] == pytest.approx(analytic, rel=1e-2)


def test_three_level_carrier_is_synthesised_in_the_rotating_frame(transmon: sx.Transmon) -> None:
    """The compiled drive is a sampled waveform at the |0>-|1> frequency."""
    experiment = sx.Rabi(transmon, amplitudes=[0.02], duration=100.0)
    program, _, _ = experiment._build_program(experiment._cases())
    evolves = [op for op in program.operations if op["op"] == "evolve"]
    assert len(evolves) == 1
    samples = evolves[0]["drive_samples"][0]
    times = evolves[0]["time_points"]
    assert len(samples) == len(times)
    # Rotating frame: only the (slow) envelope remains once the carrier is
    # removed, so the samples must be real and non-negative for a constant pulse.
    values = [sx.decode_complex(value) for value in samples]
    assert max(abs(value.imag) for value in values) < 1e-12
    assert min(value.real for value in values) > 0.0


def test_three_level_leakage_falls_with_pulse_length(transmon: sx.Transmon) -> None:
    """Leakage to |2> scales as ~1/T^2 with pulse length (bandwidth effect).

    A pi-pulse needs A = pi/(T*|X01|); longer pulses have narrower bandwidth
    relative to the anharmonicity, so leakage drops steeply.
    """
    c01 = abs(transmon.drive_operator_eigenbasis()[0, 1])
    leakage = {}
    for duration in (20.0, 100.0, 400.0):
        amplitude = np.pi / (duration * c01)
        result = sx.Rabi(transmon, amplitudes=[amplitude], duration=duration).run()
        leakage[duration] = result.populations[0, 2]
        # A short pulse under-rotates slightly instead of fully inverting.
        assert result.populations[0, 1] > 0.98
    assert leakage[20.0] > leakage[100.0] > leakage[400.0]
    # 20x longer pulse -> roughly 400x less leakage (1/T^2).
    assert leakage[400.0] < leakage[20.0] / 100.0

